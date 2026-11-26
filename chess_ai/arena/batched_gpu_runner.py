"""
chess_ai/arena/batched_gpu_runner.py
Bộ điều phối Đa ván Song song Gom Batch GPU (Multi-Game Batched GPU Match Runner) — 100% Python + PyTorch:
  - Chạy đồng thời K ván cờ (ví dụ 10–14 ván) cho Tác tử Neural-MCTS (Level 7 / Level 8).
  - Gom toàn bộ nút lá từ cả K cây MCTS vào MỘT lượt forward GPU duy nhất (batch 64–128 thế cờ, AMP FP16)
    kèm bảng Zobrist EvalCache (32.768 mục) chia sẻ xuyên ván.
  - Hỗ trợ cả đối thủ GPU trực tiếp (Level 5 Policy-only & Level 8 AlphaZero MCTS) lẫn đối thủ CPU đa tiến trình
    (Level 1 / Level 2 / Level 3 / Level 4 qua ProcessPoolExecutor, bảo toàn lịch sử lặp nước 3 lần).
  - Xuất bản ghi ván đấu tương thích 100% schema JSONL của Round-Robin 4.200 ván & Dual-Mode 1.200 ván.
"""

from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import chess
import numpy as np
import torch

from chess_ai.agents.level5_supervised import build_resnet_from_config
from chess_ai.arena.match import _termination_reason
from chess_ai.arena.metrics import compute_latency_stats, paired_bootstrap_confidence_interval, wilson_confidence_interval
from chess_ai.core.board_tensor import action_index_to_move, board_to_tensor, get_legal_action_mask
from chess_ai.core.chess_env import ChessEnv
from chess_ai.core.zobrist import compute_zobrist_hash
from chess_ai.search.mcts_node import MCTSNode
from chess_ai.search.mcts_puct import (
    EvalCache,
    _apply_virtual_loss,
    _backpropagate,
    _build_history_zobrist_counts,
    _cache_get,
    _cache_put,
    _find_mate_blunders,
    _find_mate_in_1,
    _find_mate_in_2,
    _is_fast_terminal,
    _logits_to_legal_priors,
    _revert_virtual_loss,
    _select_puct_child,
)


_WORKER_AGENT: Any = None
_WORKER_AGENT_KEY: Optional[Tuple[str, str]] = None


def _extract_reversible_history(board: chess.Board) -> Tuple[str, List[str]]:
    """Trích xuất (root_fen, danh_sách_uci_khả_nghịch) để bảo toàn chính xác hòa lặp nước 3 lần."""
    if not board.move_stack or board.halfmove_clock == 0:
        return board.fen(), []
    tmp = board.copy(stack=True)
    steps_back = min(len(tmp.move_stack), board.halfmove_clock)
    tail_rev: List[str] = []
    for _ in range(steps_back):
        mv = tmp.pop()
        tail_rev.append(mv.uci())
    tail_rev.reverse()
    return tmp.fen(), tail_rev


def _cpu_opponent_select_move_worker(
    task: Tuple[str, Dict[str, Any], str, List[str], Optional[float], Optional[int], int]
) -> Tuple[str, float, float, float]:
    """Chạy nước đi của đối thủ CPU trong tiến trình riêng, trả về (move_uci, elapsed_ms, nodes, sims)."""
    global _WORKER_AGENT, _WORKER_AGENT_KEY
    opp_type, opp_kwargs, base_fen, tail_ucis, time_limit, workload, seed = task

    key = (opp_type, repr(sorted(opp_kwargs.items())))
    if _WORKER_AGENT is None or _WORKER_AGENT_KEY != key:
        from chess_ai.agents.registry import create_agent
        torch.set_num_threads(1)
        _WORKER_AGENT = create_agent(opp_type, **opp_kwargs)
        _WORKER_AGENT_KEY = key

    if hasattr(_WORKER_AGENT, "tt") and len(tail_ucis) == 0 and len(base_fen.split()) >= 6 and base_fen.split()[5] in ("1", "2", "3", "4", "5"):
        _WORKER_AGENT.tt.clear()

    env = ChessEnv(fen=base_fen)
    for uci in tail_ucis:
        env.step(chess.Move.from_uci(uci))

    t0 = time.perf_counter()
    mv = _WORKER_AGENT.select_move(env, time_limit=time_limit, max_workload=workload)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    stats = _WORKER_AGENT.last_search_stats or {}
    nodes = float(stats.get("nodes", 0.0))
    sims = float(stats.get("simulations", 0.0))
    return mv.uci(), elapsed_ms, nodes, sims


def _load_resnet_on_device(ckpt_path: str, device: torch.device) -> torch.nn.Module:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = payload.get("model_config") if isinstance(payload, dict) else None
    model = build_resnet_from_config(model_cfg)
    sd = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
    model.load_state_dict(sd)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def _batch_eval_gpu(
    boards: List[chess.Board],
    legal_moves_list: List[List[chess.Move]],
    model: torch.nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> List[Tuple[Dict[chess.Move, float], float]]:
    if not boards:
        return []
    tensors = np.stack([board_to_tensor(b) for b in boards], axis=0)
    x = torch.from_numpy(tensors).to(device, non_blocking=True)
    amp_ok = use_amp and device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, enabled=amp_ok):
        logits_t, value_t = model(x)
    logits_batch = np.nan_to_num(logits_t.float().detach().cpu().numpy(), nan=0.0, posinf=50.0, neginf=-50.0)
    values_batch = np.nan_to_num(value_t.float().squeeze(-1).detach().cpu().numpy(), nan=0.0, posinf=1.0, neginf=-1.0)

    out: List[Tuple[Dict[chess.Move, float], float]] = []
    for i, (b, moves) in enumerate(zip(boards, legal_moves_list)):
        if not moves:
            out.append(({}, 0.0))
            continue
        priors = _logits_to_legal_priors(logits_batch[i], moves, b.turn)
        val = float(np.clip(float(values_batch[i]), -1.0, 1.0))
        out.append((priors, val))
    return out


@torch.no_grad()
def _batch_select_level5_gpu(
    boards: List[chess.Board],
    model: torch.nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[List[chess.Move], float]:
    """Chọn nước đi Policy-only (Level 5) theo batch trực tiếp trên GPU cực nhanh."""
    t0 = time.perf_counter()
    tensors = np.stack([board_to_tensor(b) for b in boards], axis=0)
    x = torch.from_numpy(tensors).to(device, non_blocking=True)
    amp_ok = use_amp and device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, enabled=amp_ok):
        logits_t, _ = model(x)
    logits_np = np.nan_to_num(logits_t.float().detach().cpu().numpy(), nan=0.0, posinf=50.0, neginf=-50.0)

    moves: List[chess.Move] = []
    for i, b in enumerate(boards):
        legal = list(b.legal_moves)
        if len(legal) == 1:
            moves.append(legal[0])
            continue
        mask = get_legal_action_mask(b)
        masked = np.where(mask > 0.5, logits_np[i], -1e9)
        best_idx = int(np.argmax(masked))
        moves.append(action_index_to_move(best_idx, b))
    amortized_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(boards))
    return moves, amortized_ms


@dataclass
class _GameSlot:
    game_idx: int
    opening_idx: int
    opening_id: str
    opening_fen: str
    seed_round: int
    puct_is_white: bool
    seed: int
    match_id: str
    matchup_id: str
    budget_mode: str
    env: ChessEnv
    puct_root: Optional[MCTSNode] = None
    opp_root: Optional[MCTSNode] = None
    moves_uci: List[str] = field(default_factory=list)
    plies: int = 0
    puct_latencies_ms: List[float] = field(default_factory=list)
    opp_latencies_ms: List[float] = field(default_factory=list)
    puct_sims_total: float = 0.0
    opp_nodes_total: float = 0.0
    opp_sims_total: float = 0.0
    finished: bool = False


def search_puct_multi_game(
    slots: List[_GameSlot],
    model: torch.nn.Module,
    device: torch.device,
    simulations: int = 500,
    c_puct: float = 1.15,
    fpu_reduction: float = 0.30,
    leaf_batch_per_game: int = 8,
    tactical_guardrail: bool = True,
    subtree_reuse: bool = True,
    shared_cache: Optional[EvalCache] = None,
    max_cache_size: int = 32768,
    use_amp: bool = True,
    root_attr: str = "puct_root",
    time_limit_sec: Optional[float] = None,
) -> List[Tuple[chess.Move, float, float]]:
    """Thực thi tìm kiếm PUCT đồng thời cho danh sách `slots` trên GPU."""
    n_games = len(slots)
    if n_games == 0:
        return []

    t_start = time.perf_counter()
    deadline = (t_start + float(time_limit_sec) * max(1.0, 0.35 * n_games)) if time_limit_sec is not None else None
    selected_moves: List[Optional[chess.Move]] = [None] * n_games
    sims_done: List[int] = [0] * n_games
    roots: List[Optional[MCTSNode]] = [None] * n_games
    hist_counts_list: List[Dict[int, int]] = [{} for _ in range(n_games)]
    active_indices: List[int] = []

    uncached_root_idx: List[int] = []
    uncached_root_boards: List[chess.Board] = []
    uncached_root_moves: List[List[chess.Move]] = []
    uncached_root_zkeys: List[int] = []

    for i, slot in enumerate(slots):
        board = slot.env.board
        legal_moves = list(board.legal_moves)
        cur_saved_root: Optional[MCTSNode] = getattr(slot, root_attr)
        if len(legal_moves) == 1:
            mv = legal_moves[0]
            if subtree_reuse and cur_saved_root is not None:
                reusable = cur_saved_root.find_reusable_root(compute_zobrist_hash(board))
                if reusable is not None and mv in reusable.children:
                    ch = reusable.children[mv]
                    ch.parent = None
                    setattr(slot, root_attr, ch)
                else:
                    setattr(slot, root_attr, None)
            selected_moves[i] = mv
            continue

        if tactical_guardrail:
            m1 = _find_mate_in_1(board, legal_moves)
            if m1 is not None:
                setattr(slot, root_attr, None)
                selected_moves[i] = m1
                continue
            m2 = _find_mate_in_2(board, legal_moves)
            if m2 is not None:
                setattr(slot, root_attr, None)
                selected_moves[i] = m2
                continue

        z_root = compute_zobrist_hash(board)
        hist_counts_list[i] = _build_history_zobrist_counts(board)

        root_node: Optional[MCTSNode] = None
        if subtree_reuse and cur_saved_root is not None:
            root_node = cur_saved_root.find_reusable_root(z_root)
        if root_node is None:
            root_node = MCTSNode(zobrist_key=z_root)
        else:
            root_node.parent = None
            root_node.zobrist_key = z_root

        roots[i] = root_node
        active_indices.append(i)

        if not root_node.is_expanded():
            cached = _cache_get(shared_cache, z_root)
            if cached is not None:
                root_node.expand(legal_moves, priors=cached[0])
            else:
                uncached_root_idx.append(i)
                uncached_root_boards.append(board)
                uncached_root_moves.append(legal_moves)
                uncached_root_zkeys.append(z_root)

    if uncached_root_idx:
        root_outs = _batch_eval_gpu(
            uncached_root_boards, uncached_root_moves, model, device, use_amp=use_amp
        )
        for idx_i, moves_i, zk_i, (priors_i, val_i) in zip(
            uncached_root_idx, uncached_root_moves, uncached_root_zkeys, root_outs
        ):
            _cache_put(shared_cache, zk_i, priors_i, val_i, max_cache_size)
            r_node = roots[idx_i]
            assert r_node is not None
            r_node.expand(moves_i, priors=priors_i)

    max_sims = 100_000 if time_limit_sec is not None else max(1, int(simulations))
    b_per_game = max(1, int(leaf_batch_per_game))

    while True:
        if deadline is not None and any(sims_done[i] > 0 for i in active_indices) and time.perf_counter() >= deadline:
            break
        still_running = [i for i in active_indices if sims_done[i] < max_sims]
        if not still_running:
            break

        pending_meta: List[Tuple[int, MCTSNode, List[chess.Move], int]] = []
        pending_boards: List[chess.Board] = []
        pending_moves: List[List[chess.Move]] = []
        immediate_updates: List[Tuple[int, MCTSNode, float]] = []

        for i in still_running:
            root_node = roots[i]
            assert root_node is not None
            base_board = slots[i].env.board
            h_counts = hist_counts_list[i]
            quota = min(b_per_game, max_sims - sims_done[i])

            for _ in range(quota):
                node = root_node
                work_board = base_board.copy(stack=False)
                depth = 0
                path_counts: Dict[int, int] = {}

                while node.is_expanded():
                    move, child = _select_puct_child(node, c_puct, fpu_reduction=fpu_reduction)
                    work_board.push(move)
                    depth += 1
                    if child.zobrist_key is None:
                        child.zobrist_key = compute_zobrist_hash(work_board)
                    path_counts[child.zobrist_key] = path_counts.get(child.zobrist_key, 0) + 1
                    node = child

                _apply_virtual_loss(node)
                z_key = node.zobrist_key if node.zobrist_key is not None else compute_zobrist_hash(work_board)
                total_rep = h_counts.get(z_key, 0) + path_counts.get(z_key, 0)

                if total_rep >= 3 or (depth >= 2 and total_rep >= 2):
                    immediate_updates.append((i, node, 0.0))
                    continue

                term_val = _is_fast_terminal(work_board)
                if term_val is not None:
                    immediate_updates.append((i, node, term_val))
                    continue

                node_moves = list(work_board.legal_moves)
                if not node_moves:
                    immediate_updates.append((i, node, 0.0))
                    continue

                cached = _cache_get(shared_cache, z_key)
                if cached is not None:
                    priors_c, val_c = cached
                    if not node.is_expanded():
                        node.expand(node_moves, priors=priors_c)
                    immediate_updates.append((i, node, val_c))
                    continue

                pending_meta.append((i, node, node_moves, z_key))
                pending_boards.append(work_board)
                pending_moves.append(node_moves)

        for i, node, val in immediate_updates:
            _revert_virtual_loss(node)
            _backpropagate(node, val)
            sims_done[i] += 1

        if pending_meta:
            batch_outs = _batch_eval_gpu(
                pending_boards, pending_moves, model, device, use_amp=use_amp
            )
            for (i, node, moves_i, z_key), (priors_i, leaf_val) in zip(pending_meta, batch_outs):
                _cache_put(shared_cache, z_key, priors_i, leaf_val, max_cache_size)
                if not node.is_expanded():
                    node.expand(moves_i, priors=priors_i)
                _revert_virtual_loss(node)
                _backpropagate(node, leaf_val)
                sims_done[i] += 1

    for i in active_indices:
        root_node = roots[i]
        assert root_node is not None
        board = slots[i].env.board
        cand_items = list(root_node.children.items())
        if tactical_guardrail and len(cand_items) > 1:
            blunders = _find_mate_blunders(board, [m for m, _ in cand_items])
            safe_items = [(m, c) for m, c in cand_items if m not in blunders]
            if safe_items:
                cand_items = safe_items

        best_move, _ = max(
            cand_items,
            key=lambda item: (item[1].visit_count, item[1].q_value, item[1].prior),
        )
        selected_moves[i] = best_move
        setattr(slots[i], root_attr, root_node if subtree_reuse else None)

    total_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    amortized_ms = total_elapsed_ms / max(1, n_games)
    results: List[Tuple[chess.Move, float, float]] = []
    for i in range(n_games):
        mv = selected_moves[i]
        assert mv is not None
        results.append((mv, amortized_ms, float(sims_done[i])))
    return results


def run_batched_gpu_series(
    puct_checkpoint: str,
    opponent_id: str,
    openings_fens: List[str],
    opening_ids: Optional[List[str]] = None,
    puct_name: str = "Level7_GuidedMCTS",
    opponent_name: str = "Level3_AlphaBeta",
    opponent_kwargs: Optional[Dict[str, Any]] = None,
    puct_simulations: int = 500,
    c_puct: float = 1.15,
    fpu_reduction: float = 0.30,
    leaf_batch_per_game: int = 8,
    concurrent_games: int = 12,
    cpu_workers: int = 4,
    opponent_workload: Optional[int] = 4000,
    opponent_time_limit: Optional[float] = None,
    puct_time_limit: Optional[float] = None,
    tactical_guardrail: bool = True,
    max_plies: int = 200,
    seeds: Tuple[int, ...] = (42,),
    matchup_id: str = "GPU_MATCHUP",
    budget_mode: str = "Workload_RR200_7x7",
    puct_first_in_pair_id: bool = True,
    device_str: Optional[str] = None,
    existing_match_ids: Optional[set] = None,
    progress_callback: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Chạy loạt trận đối kháng đảo màu 50/50 bằng kiến trúc Multi-Game Batched GPU.
    Trả về summary kèm danh sách `records` chuẩn 100% schema JSONL của giải đấu.
    """
    t0 = time.perf_counter()
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    opp_kw = dict(opponent_kwargs or {})
    skip_ids = existing_match_ids or set()

    model = _load_resnet_on_device(puct_checkpoint, device)

    # Đối thủ chạy trực tiếp trên GPU nếu là level5 hoặc level8!
    gpu_opp_model: Optional[torch.nn.Module] = None
    opp_cache: EvalCache = OrderedDict()
    if opponent_id in ("level5", "level8"):
        opp_ckpt = opp_kw.get("checkpoint_path", "checkpoints/best_model.pt")
        gpu_opp_model = _load_resnet_on_device(opp_ckpt, device)

    op_ids = opening_ids if opening_ids is not None else [f"OP_{i+1:02d}" for i in range(len(openings_fens))]
    queue: List[_GameSlot] = []
    g_counter = 0
    for s_round, s_val in enumerate(seeds, start=1):
        for op_idx, (op_id, fen) in enumerate(zip(op_ids, openings_fens)):
            # Giữ đúng quy ước đặt tên __w / __b theo tác tử đầu tiên của cặp
            orientations = [(True, "w"), (False, "b")] if puct_first_in_pair_id else [(False, "w"), (True, "b")]
            for puct_is_w, side_suffix in orientations:
                g_counter += 1
                m_id = f"{matchup_id}__{op_id}__s{s_round}__{side_suffix}"
                if m_id in skip_ids:
                    continue
                queue.append(
                    _GameSlot(
                        game_idx=g_counter,
                        opening_idx=op_idx,
                        opening_id=op_id,
                        opening_fen=fen,
                        seed_round=s_round,
                        puct_is_white=puct_is_w,
                        seed=int(s_val) + op_idx * 10 + (0 if side_suffix == "w" else 1),
                        match_id=m_id,
                        matchup_id=matchup_id,
                        budget_mode=budget_mode,
                        env=ChessEnv(fen=fen),
                    )
                )

    total_games = len(queue)
    next_q_idx = min(concurrent_games, total_games)
    active: List[_GameSlot] = queue[:next_q_idx]

    shared_cache: EvalCache = OrderedDict()
    completed_records: List[Dict[str, Any]] = []
    wins = draws = losses = 0

    n_cpu = max(1, int(cpu_workers))
    cpu_pool = ProcessPoolExecutor(max_workers=n_cpu) if gpu_opp_model is None and total_games > 0 else None
    try:
        while active:
            puct_turn_slots: List[_GameSlot] = []
            opp_turn_slots: List[_GameSlot] = []

            for slot in active:
                is_white = slot.env.board.turn == chess.WHITE
                if is_white == slot.puct_is_white:
                    puct_turn_slots.append(slot)
                else:
                    opp_turn_slots.append(slot)

            opp_futures = []
            if opp_turn_slots and cpu_pool is not None:
                opp_tasks = []
                for slot in opp_turn_slots:
                    b_fen, t_ucis = _extract_reversible_history(slot.env.board)
                    opp_tasks.append(
                        (opponent_id, opp_kw, b_fen, t_ucis, opponent_time_limit, opponent_workload, slot.seed)
                    )
                opp_futures = [cpu_pool.submit(_cpu_opponent_select_move_worker, t) for t in opp_tasks]

            if puct_turn_slots:
                puct_outs = search_puct_multi_game(
                    slots=puct_turn_slots,
                    model=model,
                    device=device,
                    simulations=puct_simulations,
                    c_puct=c_puct,
                    fpu_reduction=fpu_reduction,
                    leaf_batch_per_game=leaf_batch_per_game,
                    tactical_guardrail=tactical_guardrail,
                    subtree_reuse=True,
                    shared_cache=shared_cache,
                    max_cache_size=32768,
                    use_amp=False,
                    root_attr="puct_root",
                    time_limit_sec=puct_time_limit,
                )
                for slot, (mv, lat_ms, n_sims) in zip(puct_turn_slots, puct_outs):
                    slot.env.step(mv)
                    slot.moves_uci.append(mv.uci())
                    slot.plies += 1
                    slot.puct_latencies_ms.append(lat_ms)
                    slot.puct_sims_total += n_sims

            if opp_turn_slots:
                if gpu_opp_model is not None:
                    if opponent_id == "level5":
                        opp_moves, opp_ms = _batch_select_level5_gpu(
                            [s.env.board for s in opp_turn_slots], gpu_opp_model, device, use_amp=False
                        )
                        for slot, mv in zip(opp_turn_slots, opp_moves):
                            slot.env.step(mv)
                            slot.moves_uci.append(mv.uci())
                            slot.plies += 1
                            slot.opp_latencies_ms.append(opp_ms)
                            slot.opp_nodes_total += 1.0
                    else:  # level8 AlphaZero PUCT trên GPU
                        opp_sims = int(opponent_workload or opp_kw.get("simulations", 100))
                        opp_outs = search_puct_multi_game(
                            slots=opp_turn_slots,
                            model=gpu_opp_model,
                            device=device,
                            simulations=opp_sims,
                            c_puct=1.414,
                            fpu_reduction=0.20,
                            leaf_batch_per_game=8,
                            tactical_guardrail=False,
                            subtree_reuse=True,
                            shared_cache=opp_cache,
                            max_cache_size=32768,
                            use_amp=False,
                            root_attr="opp_root",
                            time_limit_sec=opponent_time_limit,
                        )
                        for slot, (mv, lat_ms, n_sims) in zip(opp_turn_slots, opp_outs):
                            slot.env.step(mv)
                            slot.moves_uci.append(mv.uci())
                            slot.plies += 1
                            slot.opp_latencies_ms.append(lat_ms)
                            slot.opp_nodes_total += n_sims
                            slot.opp_sims_total += n_sims
                else:
                    for slot, fut in zip(opp_turn_slots, opp_futures):
                        mv_uci, lat_ms, nodes, sims = fut.result()
                        slot.env.step(chess.Move.from_uci(mv_uci))
                        slot.moves_uci.append(mv_uci)
                        slot.plies += 1
                        slot.opp_latencies_ms.append(lat_ms)
                        slot.opp_nodes_total += nodes
                        slot.opp_sims_total += sims

            next_active: List[_GameSlot] = []
            for slot in active:
                hit_max = (not slot.env.is_terminal()) and (slot.plies >= max_plies)
                if slot.env.is_terminal() or hit_max:
                    slot.finished = True
                    res_val = slot.env.result() if slot.env.is_terminal() else 0.0
                    if res_val == 1.0:
                        res_str = "1-0"
                        w_sc, b_sc = 1.0, 0.0
                    elif res_val == -1.0:
                        res_str = "0-1"
                        w_sc, b_sc = 0.0, 1.0
                    else:
                        res_str = "1/2-1/2"
                        w_sc, b_sc = 0.5, 0.5

                    p_score = w_sc if slot.puct_is_white else b_sc
                    if p_score == 1.0:
                        wins += 1
                    elif p_score == 0.5:
                        draws += 1
                    else:
                        losses += 1

                    w_lats = slot.puct_latencies_ms if slot.puct_is_white else slot.opp_latencies_ms
                    b_lats = slot.opp_latencies_ms if slot.puct_is_white else slot.puct_latencies_ms
                    w_stat = compute_latency_stats(w_lats)
                    b_stat = compute_latency_stats(b_lats)
                    w_sec = sum(w_lats) / 1000.0
                    b_sec = sum(b_lats) / 1000.0

                    w_nodes = slot.puct_sims_total if slot.puct_is_white else slot.opp_nodes_total
                    b_nodes = slot.opp_nodes_total if slot.puct_is_white else slot.puct_sims_total
                    w_sims = slot.puct_sims_total if slot.puct_is_white else slot.opp_sims_total
                    b_sims = slot.opp_sims_total if slot.puct_is_white else slot.puct_sims_total

                    rec = {
                        "game_idx": slot.game_idx,
                        "opening_idx": slot.opening_idx,
                        "match_id": slot.match_id,
                        "matchup_id": slot.matchup_id,
                        "opening_id": slot.opening_id,
                        "opening_fen": slot.opening_fen,
                        "seed_round": slot.seed_round,
                        "budget_mode": slot.budget_mode,
                        "white": puct_name if slot.puct_is_white else opponent_name,
                        "black": opponent_name if slot.puct_is_white else puct_name,
                        "puct_color": "W" if slot.puct_is_white else "B",
                        "result": res_str,
                        "white_score": w_sc,
                        "black_score": b_sc,
                        "puct_score": p_score,
                        "termination": _termination_reason(slot.env, hit_max),
                        "total_plies": slot.plies,
                        "random_seed": slot.seed,
                        "white_avg_latency_ms": round(w_stat["avg_ms"], 3),
                        "white_p95_latency_ms": round(w_stat["p95_ms"], 3),
                        "black_avg_latency_ms": round(b_stat["avg_ms"], 3),
                        "black_p95_latency_ms": round(b_stat["p95_ms"], 3),
                        "puct_avg_ms": round(w_stat["avg_ms"] if slot.puct_is_white else b_stat["avg_ms"], 2),
                        "opp_avg_ms": round(b_stat["avg_ms"] if slot.puct_is_white else w_stat["avg_ms"], 2),
                        "white_avg_nps": round(w_nodes / w_sec, 2) if w_sec > 0 else 0.0,
                        "black_avg_nps": round(b_nodes / b_sec, 2) if b_sec > 0 else 0.0,
                        "white_avg_sps": round(w_sims / w_sec, 2) if w_sec > 0 else 0.0,
                        "black_avg_sps": round(b_sims / b_sec, 2) if b_sec > 0 else 0.0,
                        "moves_uci": slot.moves_uci,
                    }
                    completed_records.append(rec)
                    if progress_callback is not None:
                        progress_callback(len(completed_records), total_games, rec)

                    if next_q_idx < total_games:
                        next_active.append(queue[next_q_idx])
                        next_q_idx += 1
                else:
                    next_active.append(slot)
            active = next_active
    finally:
        if cpu_pool is not None:
            cpu_pool.shutdown(wait=True)

    completed_records.sort(key=lambda r: r["random_seed"])
    elapsed_sec = time.perf_counter() - t0
    score_rate = (wins + 0.5 * draws) / max(1, total_games)
    w_lo, w_hi = wilson_confidence_interval(score_rate, total_games) if total_games > 0 else (0.0, 0.0)

    pair_map: Dict[int, List[float]] = {}
    for r in completed_records:
        pair_map.setdefault(r["opening_idx"], []).append(float(r["puct_score"]))
    pair_avgs = [float(np.mean(v)) for v in pair_map.values() if v]
    b_lo, b_hi = paired_bootstrap_confidence_interval(pair_avgs, seed=42) if len(pair_avgs) >= 2 else (w_lo, w_hi)

    return {
        "puct_name": puct_name,
        "opponent_name": opponent_name,
        "puct_checkpoint": puct_checkpoint,
        "device": str(device),
        "puct_simulations": puct_simulations,
        "concurrent_games": concurrent_games,
        "cpu_workers": n_cpu,
        "games": total_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_pct": round(score_rate * 100.0, 2),
        "wilson_ci95_pct": [round(w_lo * 100.0, 2), round(w_hi * 100.0, 2)],
        "bootstrap_ci95_pct": [round(b_lo * 100.0, 2), round(b_hi * 100.0, 2)],
        "puct_amortized_ms_per_move": round(float(np.mean([r["puct_avg_ms"] for r in completed_records])), 2) if completed_records else 0.0,
        "opp_avg_ms_per_move": round(float(np.mean([r["opp_avg_ms"] for r in completed_records])), 2) if completed_records else 0.0,
        "wall_time_sec": round(elapsed_sec, 2),
        "sec_per_game": round(elapsed_sec / max(1, total_games), 2) if total_games > 0 else 0.0,
        "cache_entries": len(shared_cache),
        "records": completed_records,
    }
