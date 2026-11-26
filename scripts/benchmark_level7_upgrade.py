"""
scripts/benchmark_level7_upgrade.py
Thực nghiệm đối kháng trực tiếp bản nâng cấp thuần Neural-MCTS Level 7 v2
(checkpoints/l7_value_v2.pt — đóng băng Policy Level 5 + ValueTowerV2 + mở rộng sims GPU)
đấu công bằng với Level 3 Alpha-Beta (max_nodes=4000) trên bộ khai cuộc chuẩn openings_50.epd.
"""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from chess_ai.agents.level3_alphabeta import Level3AlphaBetaAgent
from chess_ai.agents.level7_guided_mcts import Level7GuidedMCTSAgent
from chess_ai.arena.match import play_single_match
from chess_ai.arena.metrics import wilson_confidence_interval
from chess_ai.utils.epd import load_epd_file


def run_matchup(
    label: str,
    l7_kwargs: Dict[str, Any],
    openings: List[Any],
    l3_nodes: int = 4000,
    max_plies: int = 240,
) -> Dict[str, Any]:
    l7 = Level7GuidedMCTSAgent(**l7_kwargs)
    l3 = Level3AlphaBetaAgent(default_depth=3, max_nodes=l3_nodes)

    wins = draws = losses = 0
    l7_lats: List[float] = []
    l3_lats: List[float] = []
    game_logs: List[Dict[str, Any]] = []

    total_games = len(openings) * 2
    t_start = time.perf_counter()
    print(f"\n=== {label} ({total_games} ván vs Level3 max_nodes={l3_nodes}) ===", flush=True)

    g_idx = 0
    for op_idx, op in enumerate(openings):
        fen = op.fen if hasattr(op, "fen") else op["fen"]
        for l7_as_white in (True, False):
            g_idx += 1
            seed = 1000 + op_idx * 10 + (0 if l7_as_white else 1)
            if l7_as_white:
                rec = play_single_match(
                    white_agent=l7,
                    black_agent=l3,
                    initial_fen=fen,
                    white_workload=l7.simulations,
                    black_workload=l3_nodes,
                    max_plies=max_plies,
                    seed=seed,
                )
                score = rec["white_score"]
                l7_lat = rec["white_avg_latency_ms"]
                l3_lat = rec["black_avg_latency_ms"]
                color_tag = "W"
            else:
                rec = play_single_match(
                    white_agent=l3,
                    black_agent=l7,
                    initial_fen=fen,
                    white_workload=l3_nodes,
                    black_workload=l7.simulations,
                    max_plies=max_plies,
                    seed=seed,
                )
                score = rec["black_score"]
                l7_lat = rec["black_avg_latency_ms"]
                l3_lat = rec["white_avg_latency_ms"]
                color_tag = "B"

            if score == 1.0:
                wins += 1
                res_tag = "WIN"
            elif score == 0.5:
                draws += 1
                res_tag = "DRAW"
            else:
                losses += 1
                res_tag = "LOSS"

            l7_lats.append(l7_lat)
            l3_lats.append(l3_lat)
            game_logs.append(
                {
                    "game": g_idx,
                    "opening_idx": op_idx,
                    "l7_color": color_tag,
                    "result": rec["result"],
                    "l7_score": score,
                    "termination": rec["termination"],
                    "plies": rec["total_plies"],
                    "l7_avg_ms": l7_lat,
                    "l3_avg_ms": l3_lat,
                }
            )
            cur_score_pct = 100.0 * (wins + 0.5 * draws) / g_idx
            print(
                f"  [{g_idx:02d}/{total_games}] L7({color_tag}) -> {res_tag:4s} "
                f"({rec['termination']}, {rec['total_plies']} plies) | "
                f"Score: {wins}W-{draws}D-{losses}L ({cur_score_pct:.1f}%) | "
                f"L7 {l7_lat:.0f}ms/mv, L3 {l3_lat:.0f}ms/mv",
                flush=True,
            )

    elapsed = time.perf_counter() - t_start
    score_rate = (wins + 0.5 * draws) / max(1, total_games)
    ci_lo, ci_hi = wilson_confidence_interval(score_rate, total_games)

    summary = {
        "label": label,
        "device": str(l7.device),
        "checkpoint": l7.checkpoint_path,
        "l7_config": {k: v for k, v in l7_kwargs.items() if k != "checkpoint_path"},
        "l3_max_nodes": l3_nodes,
        "games": total_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_pct": round(score_rate * 100.0, 2),
        "wilson_ci95_pct": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
        "l7_mean_latency_ms": round(float(np.mean(l7_lats)), 1),
        "l3_mean_latency_ms": round(float(np.mean(l3_lats)), 1),
        "elapsed_sec": round(elapsed, 1),
        "games_detail": game_logs,
    }
    print(
        f"==> KẾT QUẢ {label}: {wins}W-{draws}D-{losses}L | "
        f"Score = {summary['score_pct']:.1f}% (95% CI: {summary['wilson_ci95_pct'][0]:.1f}%–{summary['wilson_ci95_pct'][1]:.1f}%) | "
        f"L7 {summary['l7_mean_latency_ms']:.0f}ms/mv | Tổng {elapsed:.1f}s",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/l7_value_v2.pt")
    parser.add_argument("--openings", type=int, default=10, help="Số khai cuộc (x2 màu = số ván)")
    parser.add_argument("--sims", type=int, default=500)
    parser.add_argument("--c-puct", type=float, default=1.15)
    parser.add_argument("--fpu", type=float, default=0.30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--l3-nodes", type=int, default=4000)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | CUDA: {torch.cuda.get_device_name(0) if device == 'cuda' else 'N/A'}", flush=True)

    openings = load_epd_file(PROJECT_ROOT / "resources" / "openings_50.epd")[: args.openings]
    ckpt = str(PROJECT_ROOT / args.ckpt)

    res = run_matchup(
        label=f"Level7_v2_PureNeuralMCTS_{args.sims}sims",
        l7_kwargs={
            "name": f"Level7_v2_{args.sims}sims",
            "checkpoint_path": ckpt,
            "simulations": args.sims,
            "c_puct": args.c_puct,
            "fpu_reduction": args.fpu,
            "batch_size": args.batch_size if device == "cuda" else 1,
            "device": device,
            "tactical_guardrail": True,
        },
        openings=openings,
        l3_nodes=args.l3_nodes,
    )

    out_dir = PROJECT_ROOT / "results" / "level7_upgrade"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "l7_v2_vs_l3_summary.json"
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã lưu kết quả tại: {out_path}", flush=True)


if __name__ == "__main__":
    main()
