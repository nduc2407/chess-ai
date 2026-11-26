"""
scripts/run_fast_gpu_matches.py
CLI chạy đối kháng tốc độ cao (nhanh gấp ~4x–6x) cho Level 7 / Level 8 trên GPU
sử dụng Multi-Game Batched GPU Runner (song song K ván cờ trên 1 GPU + đa nhân CPU cho đối thủ).
Ví dụ chạy 40 ván hoặc đủ 200 ván chuẩn (50 khai cuộc x 2 màu x 2 seeds):
  python scripts/run_fast_gpu_matches.py --ckpt checkpoints/l7_value_v2.pt --openings 20 --sims 500 --concurrent 10 --workers 4
  python scripts/run_fast_gpu_matches.py --ckpt checkpoints/l7_value_v2.pt --openings 50 --seeds 42 2026 --sims 500 --concurrent 12 --workers 4
"""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chess_ai.arena.batched_gpu_runner import run_batched_gpu_series
from chess_ai.utils.epd import load_epd_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/l7_value_v2.pt")
    parser.add_argument("--opp", type=str, default="level3", choices=["level1", "level2", "level3", "level4", "level5"])
    parser.add_argument("--openings", type=int, default=20, help="Số khai cuộc từ openings_50.epd (tối đa 50)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Danh sách seeds (1 seed = 2xopenings ván; 2 seeds = 4xopenings ván)")
    parser.add_argument("--sims", type=int, default=500)
    parser.add_argument("--c-puct", type=float, default=1.15)
    parser.add_argument("--fpu", type=float, default=0.30)
    parser.add_argument("--leaf-batch", type=int, default=8)
    parser.add_argument("--concurrent", type=int, default=10, help="Số ván cờ chạy song song cùng lúc trên GPU")
    parser.add_argument("--workers", type=int, default=4, help="Số tiến trình CPU song song cho đối thủ")
    parser.add_argument("--opp-workload", type=int, default=4000)
    parser.add_argument("--out", type=str, default="results/level7_upgrade/fast_batched_gpu_summary.json")
    args = parser.parse_args()

    openings_fens = [op.fen for op in load_epd_file(PROJECT_ROOT / "resources" / "openings_50.epd")[: args.openings]]
    total_games = len(openings_fens) * 2 * len(args.seeds)

    opp_kwargs = {}
    if args.opp == "level3":
        opp_kwargs = {"default_depth": 3, "max_nodes": args.opp_workload}
    elif args.opp == "level4":
        opp_kwargs = {"simulations": 100}

    w_cnt = d_cnt = l_cnt = 0

    def _on_game_done(done_n: int, total_n: int, rec: dict) -> None:
        nonlocal w_cnt, d_cnt, l_cnt
        sc = rec["puct_score"]
        if sc == 1.0:
            w_cnt += 1
            tag = "WIN "
        elif sc == 0.5:
            d_cnt += 1
            tag = "DRAW"
        else:
            l_cnt += 1
            tag = "LOSS"
        pct = 100.0 * (w_cnt + 0.5 * d_cnt) / max(1, done_n)
        print(
            f"  [{done_n:03d}/{total_n:03d}] Game#{rec['game_idx']:03d} L7({rec['puct_color']}) -> {tag} "
            f"({rec['termination']}, {rec['total_plies']} plies) | "
            f"Running: {w_cnt}W-{d_cnt}D-{l_cnt}L ({pct:.1f}%) | "
            f"Amortized L7 {rec['puct_avg_ms']:.0f}ms/mv",
            flush=True,
        )

    print(
        f"=== Multi-Game Batched GPU Runner: {total_games} ván "
        f"(concurrent={args.concurrent}, cpu_workers={args.workers}, sims={args.sims}) ===",
        flush=True,
    )
    summary = run_batched_gpu_series(
        puct_checkpoint=str(PROJECT_ROOT / args.ckpt),
        opponent_id=args.opp,
        openings_fens=openings_fens,
        puct_name=f"Level7_v2_{args.sims}sims",
        opponent_name=f"{args.opp}_wl{args.opp_workload}",
        opponent_kwargs=opp_kwargs,
        puct_simulations=args.sims,
        c_puct=args.c_puct,
        fpu_reduction=args.fpu,
        leaf_batch_per_game=args.leaf_batch,
        concurrent_games=args.concurrent,
        cpu_workers=args.workers,
        opponent_workload=args.opp_workload if args.opp in ("level3", "level4") else None,
        tactical_guardrail=True,
        seeds=tuple(args.seeds),
        progress_callback=_on_game_done,
    )

    out_path = PROJECT_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\n==> HOÀN TẤT {summary['games']} VÁN TRONG {summary['wall_time_sec']:.1f}s "
        f"({summary['sec_per_game']:.1f}s/ván — nhanh gấp ~4–5x tuần tự!):\n"
        f"    Kết quả: {summary['wins']}W – {summary['draws']}D – {summary['losses']}L | "
        f"Score = {summary['score_pct']:.2f}% "
        f"(Wilson 95% CI: {summary['wilson_ci95_pct'][0]:.1f}%–{summary['wilson_ci95_pct'][1]:.1f}%) | "
        f"Đã lưu: {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
