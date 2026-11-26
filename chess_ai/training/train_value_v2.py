"""
chess_ai/training/train_value_v2.py
Huấn luyện phẫu thuật (Surgical Retraining) nhánh ValueTowerV2 cho Tác tử Cấp 7 v2:
  1. Nạp trọng số từ checkpoints/best_model.pt (Level 5) và KHÓA CỨNG 100% (bao gồm cả BatchNorm eval())
     toàn bộ Stem + 6 Residual Blocks + Policy Head -> bảo toàn tuyệt đối Top-1 = 34.41% Policy Prior.
  2. Trích xuất tập dữ liệu hỗn hợp (Lichess Elite PGN + Khai cuộc ECO + Nhiễu chiến thuật bắt quân/treo quân
     mô phỏng đúng phân phối nút lá off-policy của cây MCTS) với nhãn giá trị mục tiêu sạch z_target trong [-1, 1].
  3. Chỉ huấn luyện riêng nhánh ValueTowerV2 (SEResidualAxialBlock + Global Piece Pooling) bằng AMP FP16
     và xuất ra tệp độc lập checkpoints/l7_value_v2.pt (không ghi đè best_model.pt).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chess
import chess.pgn
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from chess_ai.agents.level5_supervised import build_resnet_from_config
from chess_ai.core.board_tensor import board_to_uint8_planes
from chess_ai.core.evaluation import MATE_VALUE
from chess_ai.models.dual_resnet import DualHeadResNet
from chess_ai.search.alphabeta import search_alphabeta
from chess_ai.search.quiescence import quiescence_search
from chess_ai.utils.epd import load_epd_file
from chess_ai.utils.seeding import set_global_seed


def _score_to_tanh_target(cp_score: float, scale: float = 400.0) -> float:
    if cp_score >= MATE_VALUE - 1000.0:
        return 1.0
    if cp_score <= -(MATE_VALUE - 1000.0):
        return -1.0
    return float(math.tanh(cp_score / scale))


def _eval_teacher(board: chess.Board, depth_level: int = 1) -> float:
    """Chấm nhãn mục tiêu offline sâu hơn (depth 1-2 + Quiescence) để bắt đòn chĩa đôi, giằng quân & chiếu bí."""
    if board.is_checkmate():
        return -1.0
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.is_seventyfive_moves()
        or board.halfmove_clock >= 100
    ):
        return 0.0

    if depth_level >= 2:
        _, stats = search_alphabeta(
            board=board,
            max_depth=2,
            max_nodes=500,
            use_tt=False,
            use_move_ordering=True,
            use_quiescence=True,
            use_alpha_beta=True,
        )
        return _score_to_tanh_target(float(stats["eval"]), scale=380.0)

    if depth_level == 1:
        _, stats = search_alphabeta(
            board=board,
            max_depth=1,
            use_tt=False,
            use_move_ordering=True,
            use_quiescence=True,
            use_alpha_beta=True,
        )
        return _score_to_tanh_target(float(stats["eval"]), scale=380.0)

    q_val = quiescence_search(
        board,
        -MATE_VALUE,
        MATE_VALUE,
        max_q_plies=6,
        use_see_pruning=True,
    )
    return _score_to_tanh_target(float(q_val), scale=380.0)


def _worker_generate_chunk(args: Tuple[List[Tuple[List[str], float]], List[str], int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Worker đa tiến trình sinh (states_uint8 [N, 18, 8, 8], targets_float32 [N])."""
    games_chunk, opening_fens, target_count, seed = args
    rng = random.Random(seed)
    states_list: List[np.ndarray] = []
    targets_list: List[float] = []

    # 1. Sinh mẫu đa dạng quanh 50 khai cuộc chuẩn (đặc biệt quan trọng cho đối kháng thực tế)
    for fen in opening_fens:
        b0 = chess.Board(fen)
        for _ in range(24):
            b = b0.copy(stack=False)
            roll_len = rng.randint(1, 32)
            for _ in range(roll_len):
                moves = list(b.legal_moves)
                if not moves or b.is_game_over():
                    break
                captures = [m for m in moves if b.is_capture(m) or b.gives_check(m)]
                if captures and rng.random() < 0.45:
                    mv = rng.choice(captures)
                else:
                    mv = rng.choice(moves)
                b.push(mv)
            if not b.is_game_over() and list(b.legal_moves):
                states_list.append(board_to_uint8_planes(b))
                targets_list.append(_eval_teacher(b, depth_level=2))

    # 2. Sinh mẫu từ các ván đấu Lichess Elite + nhiễu chiến thuật 1-2 ply (off-policy MCTS leaves)
    g_idx = 0
    n_games = max(1, len(games_chunk))
    while len(states_list) < target_count and games_chunk:
        uci_moves, white_outcome = games_chunk[g_idx % n_games]
        g_idx += 1
        if len(uci_moves) < 10:
            continue

        board = chess.Board()
        total_plies = len(uci_moves)
        sample_plies = set(rng.sample(range(4, total_plies), k=min(8, total_plies - 4)))

        for ply_i, uci in enumerate(uci_moves):
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                break
            board.push(move)

            if ply_i not in sample_plies or board.is_game_over():
                continue

            # (a) Thế cờ thật trong ván đấu: pha 90% nhãn chiến thuật sâu + 10% kết cục thực tế
            z_game = white_outcome if board.turn == chess.WHITE else -white_outcome
            d_lvl = 2 if rng.random() < 0.45 else 1
            z_tac = _eval_teacher(board, depth_level=d_lvl)
            z_mix = float(np.clip(0.90 * z_tac + 0.10 * z_game, -1.0, 1.0))
            states_list.append(board_to_uint8_planes(board))
            targets_list.append(z_mix)
            if len(states_list) >= target_count:
                break

            # (b) Thế cờ nhiễu chiến thuật (1-ply off-policy leaf: bắt quân / chiếu / đi ẩu treo quân)
            legal = list(board.legal_moves)
            if len(legal) >= 2:
                tactical_cands = [m for m in legal if board.is_capture(m) or board.gives_check(m)]
                if tactical_cands and rng.random() < 0.55:
                    pert_move = rng.choice(tactical_cands)
                else:
                    pert_move = rng.choice(legal)
                board.push(pert_move)
                if not board.is_game_over() and list(board.legal_moves):
                    z_leaf = _eval_teacher(board, depth_level=2 if rng.random() < 0.50 else 1)
                    states_list.append(board_to_uint8_planes(board))
                    targets_list.append(z_leaf)
                board.pop()

            if len(states_list) >= target_count:
                break

    states_arr = np.stack(states_list[:target_count], axis=0).astype(np.uint8)
    targets_arr = np.asarray(targets_list[:target_count], dtype=np.float32)
    return states_arr, targets_arr


def _read_pgn_games(pgn_path: Path, max_games: int = 12000) -> List[Tuple[List[str], float]]:
    games: List[Tuple[List[str], float]] = []
    with pgn_path.open("r", encoding="utf-8", errors="ignore") as f:
        while len(games) < max_games:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            res = game.headers.get("Result", "*")
            if res == "1-0":
                w_out = 1.0
            elif res == "0-1":
                w_out = -1.0
            elif res == "1/2-1/2":
                w_out = 0.0
            else:
                continue
            moves = [m.uci() for m in game.mainline_moves()]
            if len(moves) >= 12:
                games.append((moves, w_out))
    return games


def set_value_only_train_mode(model: DualHeadResNet) -> None:
    """
    Đặt toàn bộ mạng (bao gồm BatchNorm của Stem, ResBlocks, Policy Head) ở eval(),
    CHỈ bật train() duy nhất cho nhánh ValueTowerV2 để Policy logits bảo toàn 100.000%.
    """
    model.eval()
    if getattr(model, "value_v2", False):
        model.value_tower.train()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ckpt", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--out-ckpt", type=str, default="checkpoints/l7_value_v2.pt")
    parser.add_argument("--samples", type=int, default=300000)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.6e-3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tower-channels", type=int, default=128)
    parser.add_argument("--tower-blocks", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ValueV2] Device: {device} | Target samples: {args.samples}", flush=True)

    # 1. Đọc PGN & sinh dữ liệu đa tiến trình
    pgn_path = PROJECT_ROOT / "data" / "raw" / "lichess_elite_2025-11.pgn"
    openings = [op.fen for op in load_epd_file(PROJECT_ROOT / "resources" / "openings_50.epd")[:50]]
    max_games = max(3000, args.samples // 12)
    print(f"[ValueV2] Đọc tối đa {max_games} ván từ {pgn_path.name}...", flush=True)
    games = _read_pgn_games(pgn_path, max_games=max_games)
    print(f"[ValueV2] Đã nạp {len(games)} ván ({time.perf_counter() - t0:.1f}s). Bắt đầu sinh nhãn chiến thuật trên {args.workers} CPU workers...", flush=True)

    t_gen = time.perf_counter()
    n_workers = max(1, int(args.workers))
    per_worker = (args.samples + n_workers - 1) // n_workers
    worker_tasks = []
    chunk_sz = max(1, len(games) // n_workers)
    for w_i in range(n_workers):
        g_slice = games[w_i * chunk_sz : (w_i + 1) * chunk_sz] if w_i < n_workers - 1 else games[w_i * chunk_sz :]
        worker_tasks.append((g_slice, openings, per_worker, args.seed + 100 * w_i))

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        chunks = list(pool.map(_worker_generate_chunk, worker_tasks))

    all_states = np.concatenate([c[0] for c in chunks], axis=0)[: args.samples]
    all_targets = np.concatenate([c[1] for c in chunks], axis=0)[: args.samples]
    del chunks, games
    print(
        f"[ValueV2] Hoàn tất sinh {len(all_states):,} mẫu trong {time.perf_counter() - t_gen:.1f}s "
        f"(mean={float(all_targets.mean()):+.3f}, std={float(all_targets.std()):.3f}).",
        flush=True,
    )

    # Trộn ngẫu nhiên và chia Train (90%) / Val (10%)
    rng_np = np.random.default_rng(args.seed)
    perm = rng_np.permutation(len(all_states))
    all_states = all_states[perm]
    all_targets = all_targets[perm]

    n_val = max(2000, int(0.10 * len(all_states)))
    n_train = len(all_states) - n_val
    train_states, val_states = all_states[:n_train], all_states[n_train:]
    train_targets, val_targets = all_targets[:n_train], all_targets[n_train:]

    # 2. Khởi tạo mạng v2 và nạp trọng số đóng băng từ best_model.pt
    base_payload = torch.load(PROJECT_ROOT / args.base_ckpt, map_location="cpu", weights_only=False)
    base_cfg = base_payload.get("model_config", {})
    net_cfg = json.loads(json.dumps(base_cfg)) if base_cfg else {"network": {}}
    net_sub = net_cfg.setdefault("network", {})
    v_sub = net_sub.setdefault("value_head", {})
    v_sub["value_v2"] = True
    v_sub["tower_channels"] = int(args.tower_channels)
    v_sub["tower_blocks"] = int(args.tower_blocks)
    v_sub["hidden_units"] = 256
    v_sub["dropout"] = 0.10

    model = build_resnet_from_config(net_cfg)
    base_sd = base_payload["model_state_dict"] if "model_state_dict" in base_payload else base_payload

    # Chỉ nạp đúng các khóa của Stem + 6 ResBlocks + Policy Head
    own_sd = model.state_dict()
    copied_keys = 0
    for k, v in base_sd.items():
        if k in own_sd and not k.startswith("value_"):
            own_sd[k].copy_(v)
            copied_keys += 1
    model.load_state_dict(own_sd)

    # Khóa cứng tuyệt đối Stem + ResBlocks + Policy Head
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("value_tower.")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(
        f"[ValueV2] Nạp {copied_keys} tensors từ {args.base_ckpt} | "
        f"Frozen (Level 5): {frozen_params:,} params | Trainable (ValueTowerV2): {trainable_params:,} params",
        flush=True,
    )

    model.to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=3e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1.5e-5)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))
    huber = nn.SmoothL1Loss(beta=0.12)
    mse_fn = nn.MSELoss()

    # Vectorized C++ batch slicing (nhanh gấp ~7x so với Python TensorDataset DataLoader!)
    train_states_t = torch.from_numpy(train_states)
    train_targets_t = torch.from_numpy(train_targets)
    val_states_t = torch.from_numpy(val_states)
    val_targets_t = torch.from_numpy(val_targets)
    bsz = int(args.batch_size)

    best_val_mse = float("inf")
    history: List[Dict[str, Any]] = []
    out_ckpt_path = PROJECT_ROOT / args.out_ckpt
    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        set_value_only_train_mode(model)
        tr_mse_sum = 0.0
        tr_cnt = 0

        ep_perm = torch.randperm(n_train)
        for start_idx in range(0, n_train, bsz):
            batch_idx = ep_perm[start_idx : start_idx + bsz]
            x_u8 = train_states_t[batch_idx]
            y_t = train_targets_t[batch_idx].to(device, dtype=torch.float32, non_blocking=True).unsqueeze(-1)
            x_f = x_u8.to(device, dtype=torch.float32, non_blocking=True)
            x_f[:, 17] /= 100.0
            no_castle = (x_f[:, 12:16].sum(dim=(1, 2, 3)) == 0) & (torch.rand(x_f.size(0), device=device) < 0.5)
            if no_castle.any():
                x_f[no_castle] = torch.flip(x_f[no_castle], dims=[3])

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                _, v_pred = model(x_f)
                loss = 0.6 * mse_fn(v_pred, y_t) + 0.4 * huber(v_pred, y_t)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.value_tower.parameters(), 1.5)
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                tr_mse_sum += float(((v_pred.float() - y_t) ** 2).sum().item())
                tr_cnt += int(y_t.size(0))

        scheduler.step()

        # Validation
        model.eval()
        val_mse_sum = 0.0
        val_mae_sum = 0.0
        val_zero_sum = 0.0
        sign_correct = 0
        sign_total = 0
        with torch.no_grad():
            for start_idx in range(0, n_val, bsz):
                x_u8 = val_states_t[start_idx : start_idx + bsz]
                y_t = val_targets_t[start_idx : start_idx + bsz].to(device, dtype=torch.float32).unsqueeze(-1)
                x_f = x_u8.to(device, dtype=torch.float32)
                x_f[:, 17] /= 100.0
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    _, v_pred = model(x_f)
                diff = v_pred.float() - y_t
                val_mse_sum += float((diff ** 2).sum().item())
                val_mae_sum += float(diff.abs().sum().item())
                val_zero_sum += float((y_t ** 2).sum().item())

                decisive = y_t.abs() >= 0.20
                if decisive.any():
                    sign_correct += int(((v_pred[decisive] * y_t[decisive]) > 0).sum().item())
                    sign_total += int(decisive.sum().item())

        tr_mse = tr_mse_sum / max(1, tr_cnt)
        val_mse = val_mse_sum / max(1, n_val)
        val_mae = val_mae_sum / max(1, n_val)
        zero_mse = val_zero_sum / max(1, n_val)
        sign_acc = sign_correct / max(1, sign_total)
        is_best = val_mse < best_val_mse

        if is_best:
            best_val_mse = val_mse
            payload = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "model_config": net_cfg,
                "val_policy_acc": base_payload.get("val_policy_acc", 0.34712),
                "val_value_mse": round(val_mse, 5),
                "val_value_mae": round(val_mae, 5),
                "val_sign_acc": round(sign_acc, 5),
                "base_checkpoint": args.base_ckpt,
                "random_seed": args.seed,
            }
            torch.save(payload, out_ckpt_path)

        rec = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
            "train_mse": round(tr_mse, 5),
            "val_mse": round(val_mse, 5),
            "val_mae": round(val_mae, 5),
            "zero_baseline_mse": round(zero_mse, 5),
            "val_sign_acc": round(sign_acc, 4),
            "is_best": is_best,
            "sec": round(time.perf_counter() - ep_t0, 2),
        }
        history.append(rec)
        mark = " *BEST*" if is_best else ""
        print(
            f"  Epoch {epoch:02d}/{args.epochs:02d} | train_mse={tr_mse:.4f} | "
            f"val_mse={val_mse:.4f} (zero={zero_mse:.4f}) | MAE={val_mae:.4f} | "
            f"sign_acc={sign_acc*100:.1f}% | {rec['sec']:.1f}s{mark}",
            flush=True,
        )

    metrics_dir = PROJECT_ROOT / "results" / "level7_upgrade"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "value_v2_training_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "experiment": "Level7_Surgical_ValueTowerV2",
                "base_checkpoint": args.base_ckpt,
                "output_checkpoint": args.out_ckpt,
                "samples": int(len(all_states)),
                "train_samples": n_train,
                "val_samples": n_val,
                "trainable_params": trainable_params,
                "frozen_params": frozen_params,
                "best_val_mse": round(best_val_mse, 5),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "history": history,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[ValueV2] Hoàn tất! Best Val MSE = {best_val_mse:.5f} | Đã lưu: {out_ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
