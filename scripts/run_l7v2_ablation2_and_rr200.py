"""
scripts/run_l7v2_ablation2_and_rr200.py
Điều phối tự động có hỗ trợ Resume từng bước cho bản nâng cấp Level 7 v2 (checkpoints/l7_value_v2.pt):
  1. Ablation 2 (100 ván / mức, N_sim = [50, 100, 200, 400, 800] <= 800 sims):
     - Phần 2A (Level 7 PUCT vs Level 2): 50 khai cuộc x 2 màu = 100 ván / mức N_sim (chạy Batched GPU).
     - Phần 2A (Level 4 UCT vs Level 2): 50 khai cuộc x 2 màu = 100 ván / mức N_sim (chạy 6 CPU workers).
     - Phần 2B (Level 7 PUCT 400 sims vs Level 5): 50 khai cuộc x 2 màu = 100 ván (chạy GPU-vs-GPU).
     - Xuất results/ablation2/ablation2_results.json & vẽ lại ablation2_mcts_sensitivity.png.
  2. Round-Robin 7×7 (200 ván/cặp = 4.200 ván):
     - KHÔNG chạy lại 15 cặp không có mặt Level 7 (3.000 ván giữ nguyên 100%).
     - CHỈ chạy lại 6 cặp có mặt Level 7 (6 x 200 = 1.200 ván) + 1 cặp Time-Control M6 (200 ván).
     - Ghép đủ 21 cặp (4.200 ván) cập nhật summary_7x7_200.json, leaderboard_7x7_200.csv, summary_6x6_200.json,
       dual_mode_200_summary.json và vẽ lại toàn bộ biểu đồ!
"""

from collections import defaultdict
import csv
from functools import partial
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from chess_ai.agents.level2_heuristic import Level2HeuristicAgent
from chess_ai.agents.level4_mcts import Level4MCTSAgent
from chess_ai.arena.batched_gpu_runner import run_batched_gpu_series
from chess_ai.arena.metrics import compute_style_metrics, wilson_confidence_interval
from chess_ai.arena.pgn_exporter import append_match_jsonl
from chess_ai.arena.tournament import run_paired_matchup
from chess_ai.utils.epd import load_epd_file
from scripts.reproduce_experiment import _plot_ablation2
from scripts.run_200games_dual_mode import plot_dual_mode_200, summarize_matchup
from scripts.run_round_robin_200_7x7_addon_l8 import AGENTS_7, compute_iterative_elo, plot_rr_7x7_200


AGENTS_6 = [a for a in AGENTS_7 if a != "Level8_AlphaZero"]


def _make_l4(sims: int) -> Level4MCTSAgent:
    return Level4MCTSAgent(simulations=sims)


def _make_l2() -> Level2HeuristicAgent:
    return Level2HeuristicAgent()


def run_ablation2_100games_up_to_800(l7_ckpt: str, l5_ckpt: str, stage_dir: Path) -> Dict[str, Any]:
    print("\n======================================================================", flush=True)
    print("PHẦN 1: ABLATION 2 — 100 VÁN/MỨC VỚI N_SIM = [50, 100, 200, 400, 800]", flush=True)
    print("======================================================================", flush=True)

    ab2_stage_file = stage_dir / "ablation2_progress.json"
    prog: Dict[str, Any] = json.loads(ab2_stage_file.read_text(encoding="utf-8")) if ab2_stage_file.exists() else {
        "puct_2a": {},
        "uct_2a": {},
        "part_2b": None,
    }

    budgets = [50, 100, 200, 400, 800]
    openings_50 = load_epd_file(PROJECT_ROOT / "resources" / "openings_50.epd")[:50]
    op_fens = [o.fen for o in openings_50]
    op_ids = [o.record_id for o in openings_50]

    # 1A-PUCT: Level 7 v2 đấu Level 2 (100 ván / mức N_sim trên Batched GPU)
    puct_curve: List[Dict[str, Any]] = []
    for n_sim in budgets:
        k = str(n_sim)
        if k in prog["puct_2a"]:
            puct_curve.append(prog["puct_2a"][k])
            print(f"  [Resume 2A-PUCT] N_sim={n_sim:3d} đã có sẵn ({prog['puct_2a'][k]['score']*100:.1f}%)", flush=True)
            continue

        t_b = time.perf_counter()
        res = run_batched_gpu_series(
            puct_checkpoint=l7_ckpt,
            opponent_id="level2",
            openings_fens=op_fens,
            opening_ids=op_ids,
            puct_name="Level7_GuidedMCTS",
            opponent_name="Level2_Heuristic",
            puct_simulations=n_sim,
            c_puct=1.15,
            fpu_reduction=0.30,
            leaf_batch_per_game=min(8, max(1, n_sim // 8)),
            concurrent_games=14,
            cpu_workers=4,
            opponent_workload=None,
            tactical_guardrail=True,
            max_plies=200,
            seeds=(42,),
            matchup_id=f"AB2A_L7_{n_sim}",
            budget_mode="workload_control",
        )
        recs = res["records"]
        w_sc = [1.0 if r["result"] == "1-0" else (0.5 if r["result"] == "1/2-1/2" else 0.0) for r in recs if r["puct_color"] == "W"]
        b_sc = [1.0 if r["result"] == "0-1" else (0.5 if r["result"] == "1/2-1/2" else 0.0) for r in recs if r["puct_color"] == "B"]
        entry = {
            "agent_a": "Level7_GuidedMCTS",
            "agent_b": "Level2_Heuristic",
            "budget_mode": "workload_control",
            "games": res["games"],
            "reused_games": 0,
            "newly_played_games": res["games"],
            "wins": res["wins"],
            "draws": res["draws"],
            "losses": res["losses"],
            "score": round(res["score_pct"] / 100.0, 4),
            "white_score": round(float(np.mean(w_sc)) if w_sc else 0.0, 4),
            "black_score": round(float(np.mean(b_sc)) if b_sc else 0.0, 4),
            "wilson_ci_95": [round(x / 100.0, 4) for x in res["wilson_ci95_pct"]],
            "bootstrap_ci_95": [round(x / 100.0, 4) for x in res["bootstrap_ci95_pct"]],
            "agent_a_avg_latency_ms": res["puct_amortized_ms_per_move"],
            "agent_b_avg_latency_ms": res["opp_avg_ms_per_move"],
            "simulations": n_sim,
        }
        prog["puct_2a"][k] = entry
        ab2_stage_file.write_text(json.dumps(prog, ensure_ascii=False, indent=2), encoding="utf-8")
        puct_curve.append(entry)
        print(
            f"  [2A-PUCT 100 ván] N_sim={n_sim:3d} -> {res['wins']}W-{res['draws']}D-{res['losses']}L "
            f"({res['score_pct']:.1f}%) | L7 {res['puct_amortized_ms_per_move']:.1f}ms ({time.perf_counter()-t_b:.1f}s)",
            flush=True,
        )

    # 2B: Level 7 (400 sims) vs Level 5 Supervised (100 ván trên GPU-vs-GPU)
    if prog["part_2b"] is not None:
        entry_2b = prog["part_2b"]
        print(f"  [Resume 2B] L7(400) vs L5 đã có sẵn ({entry_2b['score']*100:.1f}%)", flush=True)
    else:
        t_2b = time.perf_counter()
        res_2b = run_batched_gpu_series(
            puct_checkpoint=l7_ckpt,
            opponent_id="level5",
            openings_fens=op_fens,
            opening_ids=op_ids,
            puct_name="Level7_GuidedMCTS",
            opponent_name="Level5_Supervised",
            opponent_kwargs={"checkpoint_path": l5_ckpt},
            puct_simulations=400,
            c_puct=1.15,
            fpu_reduction=0.30,
            leaf_batch_per_game=8,
            concurrent_games=14,
            cpu_workers=1,
            opponent_workload=None,
            tactical_guardrail=True,
            max_plies=200,
            seeds=(42,),
            matchup_id="AB2B_L7_vs_L5_100",
            budget_mode="workload_control",
        )
        recs_2b = res_2b["records"]
        w_2b = [1.0 if r["result"] == "1-0" else (0.5 if r["result"] == "1/2-1/2" else 0.0) for r in recs_2b if r["puct_color"] == "W"]
        b_2b = [1.0 if r["result"] == "0-1" else (0.5 if r["result"] == "1/2-1/2" else 0.0) for r in recs_2b if r["puct_color"] == "B"]
        entry_2b = {
            "agent_a": "Level7_GuidedMCTS",
            "agent_b": "Level5_Supervised",
            "budget_mode": "workload_control",
            "games": res_2b["games"],
            "reused_games": 0,
            "newly_played_games": res_2b["games"],
            "wins": res_2b["wins"],
            "draws": res_2b["draws"],
            "losses": res_2b["losses"],
            "score": round(res_2b["score_pct"] / 100.0, 4),
            "white_score": round(float(np.mean(w_2b)) if w_2b else 0.0, 4),
            "black_score": round(float(np.mean(b_2b)) if b_2b else 0.0, 4),
            "wilson_ci_95": [round(x / 100.0, 4) for x in res_2b["wilson_ci95_pct"]],
            "bootstrap_ci_95": [round(x / 100.0, 4) for x in res_2b["bootstrap_ci95_pct"]],
            "agent_a_avg_latency_ms": res_2b["puct_amortized_ms_per_move"],
            "agent_b_avg_latency_ms": res_2b["opp_avg_ms_per_move"],
        }
        prog["part_2b"] = entry_2b
        ab2_stage_file.write_text(json.dumps(prog, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"  [2B 100 ván] L7(400 sims) vs L5 -> {res_2b['wins']}W-{res_2b['draws']}D-{res_2b['losses']}L "
            f"({res_2b['score_pct']:.1f}%) ({time.perf_counter()-t_2b:.1f}s)",
            flush=True,
        )

    # 1A-UCT: Level 4 UCT đấu Level 2 (100 ván / mức N_sim trên 6 CPU workers)
    uct_curve: List[Dict[str, Any]] = []
    opp_l2 = _make_l2()
    for n_sim in budgets:
        k = str(n_sim)
        if k in prog["uct_2a"]:
            uct_curve.append(prog["uct_2a"][k])
            print(f"  [Resume 2A-UCT] N_sim={n_sim:3d} đã có sẵn ({prog['uct_2a'][k]['score']*100:.1f}%)", flush=True)
            continue

        t_u = time.perf_counter()
        ag_l4 = _make_l4(n_sim)
        res_u = run_paired_matchup(
            agent_a=ag_l4,
            agent_b=opp_l2,
            openings=openings_50,
            seeds=[42],
            budget_mode="workload_control",
            workload_a=n_sim,
            workload_b=None,
            max_plies=200,
            bootstrap_resamples=2000,
            workers=6,
            factory_a=partial(_make_l4, n_sim),
            factory_b=_make_l2,
        )
        res_u["simulations"] = n_sim
        prog["uct_2a"][k] = res_u
        ab2_stage_file.write_text(json.dumps(prog, ensure_ascii=False, indent=2), encoding="utf-8")
        uct_curve.append(res_u)
        print(
            f"  [2A-UCT 100 ván] N_sim={n_sim:3d} -> {res_u['wins']}W-{res_u['draws']}D-{res_u['losses']}L "
            f"({res_u['score']*100:.1f}%) | L4 {res_u['agent_a_avg_latency_ms']:.1f}ms ({time.perf_counter()-t_u:.1f}s)",
            flush=True,
        )

    payload = {
        "experiment": "Ablation_2_MCTS_Sensitivity_And_Guidance",
        "sim_budgets": budgets,
        "games_per_budget_2a": 100,
        "games_2b": 100,
        "opponent_2a": "Level2_Heuristic",
        "part_2a_uct_level4": uct_curve,
        "part_2a_puct_level7": {"status": "completed", "curve": puct_curve},
        "part_2b_guidance_ablation": {"status": "completed", "matchups": [entry_2b]},
    }
    ab2_path = PROJECT_ROOT / "results" / "ablation2" / "ablation2_results.json"
    ab2_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_ablation2(payload, PROJECT_ROOT / "results" / "figures")
    print(f"==> HOÀN TẤT ABLATION 2 (100 ván/mức, <= 800 sims) -> {ab2_path}", flush=True)
    return payload


def _build_leaderboard_and_save(
    agents: List[str],
    all_records: List[Dict[str, Any]],
    csv_path: Path,
    json_path: Path,
    fig_path: Path,
    exp_title: str,
    total_pairs: int,
) -> List[Dict[str, Any]]:
    filtered_records = [r for r in all_records if r["white"] in agents and r["black"] in agents]
    elos = compute_iterative_elo(agents, filtered_records)
    pair_wdl = defaultdict(lambda: [0, 0, 0])
    for r in all_records:
        w, b, res = r["white"], r["black"], r["result"]
        if w not in agents or b not in agents:
            continue
        if res == "1-0":
            pair_wdl[(w, b)][0] += 1; pair_wdl[(b, w)][2] += 1
        elif res == "0-1":
            pair_wdl[(w, b)][2] += 1; pair_wdl[(b, w)][0] += 1
        else:
            pair_wdl[(w, b)][1] += 1; pair_wdl[(b, w)][1] += 1
    pair_scores = {k: (v[0] + 0.5 * v[1]) / max(1, sum(v)) for k, v in pair_wdl.items()}

    rows = []
    for ag in agents:
        sub = [r for r in all_records if (r["white"] == ag or r["black"] == ag) and r["white"] in agents and r["black"] in agents]
        w = d = l = 0
        w_pts = b_pts = 0.0
        w_g = b_g = 0
        mean_lats, p95_lats, plies_l = [], [], []
        for r in sub:
            plies_l.append(int(r.get("total_plies", 0)))
            res = r["result"]
            if r["white"] == ag:
                w_g += 1
                sc = 1.0 if res == "1-0" else (0.5 if res == "1/2-1/2" else 0.0)
                w_pts += sc
                mean_lats.append(float(r.get("white_avg_latency_ms", 0.0)))
                p95_lats.append(float(r.get("white_p95_latency_ms", 0.0)))
            else:
                b_g += 1
                sc = 1.0 if res == "0-1" else (0.5 if res == "1/2-1/2" else 0.0)
                b_pts += sc
                mean_lats.append(float(r.get("black_avg_latency_ms", 0.0)))
                p95_lats.append(float(r.get("black_p95_latency_ms", 0.0)))
            if sc == 1.0:
                w += 1
            elif sc == 0.5:
                d += 1
            else:
                l += 1
        n = w + d + l
        score = (w + 0.5 * d) / max(1, n)
        ci_lo, ci_hi = wilson_confidence_interval(score, n)
        st = compute_style_metrics(sub)
        rows.append({
            "agent": ag, "games": n, "wins": w, "draws": d, "losses": l,
            "score_pct": round(score * 100.0, 2),
            "white_score_pct": round(w_pts * 100.0 / max(1, w_g), 2),
            "black_score_pct": round(b_pts * 100.0 / max(1, b_g), 2),
            "wilson_ci_95": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
            "elo": elos[ag],
            "mean_latency_ms": round(float(np.mean(mean_lats)), 1) if mean_lats else 0.0,
            "p95_latency_ms": round(float(np.percentile(p95_lats, 95)), 1) if p95_lats else 0.0,
            "checkmate_rate": round(st.get("checkmate_rate", 0.0) * 100.0, 1),
            "castling_rate": round(st.get("castling_rate", 0.0) * 100.0, 1),
            "avg_plies": round(float(np.mean(plies_l)), 1) if plies_l else 0.0,
        })
    rows.sort(key=lambda x: (x["score_pct"], x["elo"]), reverse=True)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "agent", "games", "wins", "draws", "losses", "score_pct",
                "white_score_pct", "black_score_pct", "wilson_lo", "wilson_hi",
                "elo", "mean_latency_ms", "p95_latency_ms",
                "checkmate_rate", "castling_rate", "avg_plies",
            ],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "agent": r["agent"], "games": r["games"], "wins": r["wins"],
                "draws": r["draws"], "losses": r["losses"], "score_pct": r["score_pct"],
                "white_score_pct": r["white_score_pct"], "black_score_pct": r["black_score_pct"],
                "wilson_lo": r["wilson_ci_95"][0], "wilson_hi": r["wilson_ci_95"][1],
                "elo": r["elo"], "mean_latency_ms": r["mean_latency_ms"], "p95_latency_ms": r["p95_latency_ms"],
                "checkmate_rate": r["checkmate_rate"], "castling_rate": r["castling_rate"], "avg_plies": r["avg_plies"],
            })

    summary = {
        "experiment": exp_title,
        "games_per_pair": 200,
        "total_pairs": total_pairs,
        "total_games": sum(r["games"] for r in rows) // 2,
        "leaderboard": rows,
        "pairwise_wdl": {f"{k[0]}__vs__{k[1]}": v for k, v in pair_wdl.items()},
    }
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_rr_7x7_200(rows, pair_scores, fig_path)
    return rows


def main() -> None:
    t_all = time.perf_counter()
    l7_ckpt = str(PROJECT_ROOT / "checkpoints" / "l7_value_v2.pt")
    l5_ckpt = str(PROJECT_ROOT / "checkpoints" / "best_model.pt")
    l8_ckpt = str(PROJECT_ROOT / "checkpoints" / "l8_alphazero_best.pt")
    if not Path(l8_ckpt).exists():
        l8_ckpt = l5_ckpt

    stage_dir = PROJECT_ROOT / "results" / "level7_upgrade" / "rr200_staging"
    stage_dir.mkdir(parents=True, exist_ok=True)

    # 1. Chạy पहले cặp quan trọng nhất M4_WL_L3_vs_L7 (200 ván) + 5 cặp còn lại của Level 7 (15 cặp khác giữ nguyên 100%!)
    print("\n======================================================================", flush=True)
    print("PHẦN 1: CHẠY 6 CẶP CÓ MẶT LEVEL 7 TRONG ROUND-ROBIN (200 VÁN/CẶP = 1.200 VÁN)", flush=True)
    print("        (15 cặp = 3.000 ván của các Level còn lại giữ nguyên 100%!)", flush=True)
    print("======================================================================", flush=True)

    openings = load_epd_file(PROJECT_ROOT / "resources" / "openings_50.epd")[:50]
    op_fens = [o.fen for o in openings]
    op_ids = [o.record_id for o in openings]

    rr_dir = PROJECT_ROOT / "results" / "round_robin_200"
    dm_dir = PROJECT_ROOT / "results" / "dual_mode_200"

    l7_matchups = [
        ("M4_WL_L3_vs_L7", dm_dir / "M4_WL_L3_vs_L7_matches.jsonl", "level3", "Level3_AlphaBeta", {"default_depth": 3, "max_nodes": 4000}, 4000, 500, None, False, "Workload", 10),
        ("M3_WL_L7_vs_L5", dm_dir / "M3_WL_L7_vs_L5_matches.jsonl", "level5", "Level5_Supervised", {"checkpoint_path": l5_ckpt}, None, 500, None, True, "Workload", 14),
        ("RR_L7_vs_L8", rr_dir / "RR_L7_vs_L8_matches.jsonl", "level8", "Level8_AlphaZero", {"checkpoint_path": l8_ckpt, "simulations": 100}, 100, 500, None, True, "Workload_RR200_7x7", 12),
        ("RR_L1_vs_L7", rr_dir / "RR_L1_vs_L7_matches.jsonl", "level1", "Level1_Random", {}, None, 500, None, False, "Workload_RR200_7x7", 14),
        ("RR_L2_vs_L7", rr_dir / "RR_L2_vs_L7_matches.jsonl", "level2", "Level2_Heuristic", {}, None, 500, None, False, "Workload_RR200_7x7", 12),
        ("RR_L7_vs_L4", rr_dir / "RR_L7_vs_L4_matches.jsonl", "level4", "Level4_MCTS_UCT", {"simulations": 100}, 100, 500, None, True, "Workload_RR200_7x7", 10),
        ("M6_TC_L3_vs_L7", dm_dir / "M6_TC_L3_vs_L7_matches.jsonl", "level3", "Level3_AlphaBeta", {"default_depth": 3, "max_nodes": 4000}, None, 500, 0.15, False, "Time-Control", 8),
    ]

    for idx, (pid, final_jsonl, opp_id, opp_name, opp_kw, opp_wl, p_sims, t_lim, p_first, b_mode, conc) in enumerate(l7_matchups, 1):
        stg_jsonl = stage_dir / f"{pid}_matches.jsonl"
        existing: Dict[str, Dict[str, Any]] = {}
        if stg_jsonl.exists():
            for ln in stg_jsonl.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    existing[r["match_id"]] = r

        if len(existing) < 200:
            print(f"\n[{idx}/7] {pid} (Level7_GuidedMCTS vs {opp_name}) — đã có {len(existing)}/200, đang chạy gom batch GPU...", flush=True)

            def _cb(done_n: int, tot_n: int, rec: Dict[str, Any], _p=stg_jsonl, _ex=existing, _pid=pid) -> None:
                append_match_jsonl(str(_p), rec)
                _ex[rec["match_id"]] = rec
                if len(_ex) % 20 == 0 or len(_ex) == 200:
                    w_c = sum(1 for x in _ex.values() if x.get("puct_score") == 1.0)
                    d_c = sum(1 for x in _ex.values() if x.get("puct_score") == 0.5)
                    l_c = len(_ex) - w_c - d_c
                    pct = 100.0 * (w_c + 0.5 * d_c) / max(1, len(_ex))
                    print(f"   -> {_pid}: {len(_ex)}/200 ván | L7 {w_c}W-{d_c}D-{l_c}L ({pct:.1f}%)", flush=True)

            run_batched_gpu_series(
                puct_checkpoint=l7_ckpt,
                opponent_id=opp_id,
                openings_fens=op_fens,
                opening_ids=op_ids,
                puct_name="Level7_GuidedMCTS",
                opponent_name=opp_name,
                opponent_kwargs=opp_kw,
                puct_simulations=p_sims,
                c_puct=1.15,
                fpu_reduction=0.30,
                leaf_batch_per_game=8,
                concurrent_games=conc,
                cpu_workers=4,
                opponent_workload=opp_wl,
                opponent_time_limit=t_lim,
                puct_time_limit=t_lim,
                tactical_guardrail=True,
                max_plies=200,
                seeds=(42, 2026),
                matchup_id=pid,
                budget_mode=b_mode,
                puct_first_in_pair_id=p_first,
                existing_match_ids=set(existing.keys()),
                progress_callback=_cb,
            )

        shutil.copyfile(stg_jsonl, final_jsonl)
        recs_done = list(existing.values())[:200]
        w_l7 = sum(
            1 for r in recs_done
            if (r["result"] == "1-0" and r["white"] == "Level7_GuidedMCTS")
            or (r["result"] == "0-1" and r["black"] == "Level7_GuidedMCTS")
        )
        d_l7 = sum(1 for r in recs_done if r["result"] == "1/2-1/2")
        l_l7 = len(recs_done) - w_l7 - d_l7
        print(f"==> XONG {pid} (200 ván): Level7_GuidedMCTS đạt {w_l7}W-{d_l7}D-{l_l7}L ({(w_l7 + 0.5*d_l7)/2.0:.1f}%) vs {opp_name}", flush=True)

    # 2. Tái tổng hợp toàn bộ 4.200 ván Round-Robin 7x7 + Dual-Mode 1.200 ván
    print("\n======================================================================", flush=True)
    print("PHẦN 2: TỔNG HỢP LẠI BẢNG XẾP HẠNG ELO 4.200 VÁN & XUẤT BIỂU ĐỒ", flush=True)
    print("======================================================================", flush=True)

    all_21_files = [
        dm_dir / "M1_WL_L3_vs_L2_matches.jsonl",
        dm_dir / "M2_WL_L3_vs_L5_matches.jsonl",
        dm_dir / "M3_WL_L7_vs_L5_matches.jsonl",
        dm_dir / "M4_WL_L3_vs_L7_matches.jsonl",
        rr_dir / "RR_L1_vs_L2_matches.jsonl",
        rr_dir / "RR_L1_vs_L5_matches.jsonl",
        rr_dir / "RR_L2_vs_L5_matches.jsonl",
        rr_dir / "RR_L1_vs_L3_matches.jsonl",
        rr_dir / "RR_L1_vs_L7_matches.jsonl",
        rr_dir / "RR_L2_vs_L7_matches.jsonl",
        rr_dir / "RR_L1_vs_L4_matches.jsonl",
        rr_dir / "RR_L2_vs_L4_matches.jsonl",
        rr_dir / "RR_L5_vs_L4_matches.jsonl",
        rr_dir / "RR_L3_vs_L4_matches.jsonl",
        rr_dir / "RR_L7_vs_L4_matches.jsonl",
        rr_dir / "RR_L1_vs_L8_matches.jsonl",
        rr_dir / "RR_L5_vs_L8_matches.jsonl",
        rr_dir / "RR_L2_vs_L8_matches.jsonl",
        rr_dir / "RR_L3_vs_L8_matches.jsonl",
        rr_dir / "RR_L7_vs_L8_matches.jsonl",
        rr_dir / "RR_L4_vs_L8_matches.jsonl",
    ]
    all_records: List[Dict[str, Any]] = []
    for fp in all_21_files:
        recs = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
        all_records.extend(recs[:200])

    rows_7x7 = _build_leaderboard_and_save(
        agents=AGENTS_7,
        all_records=all_records,
        csv_path=rr_dir / "leaderboard_7x7_200.csv",
        json_path=rr_dir / "summary_7x7_200.json",
        fig_path=PROJECT_ROOT / "results" / "figures" / "fig_round_robin_7x7_200.png",
        exp_title="Full_Round_Robin_7x7_200_Games_Per_Pair",
        total_pairs=21,
    )
    _build_leaderboard_and_save(
        agents=AGENTS_6,
        all_records=all_records,
        csv_path=rr_dir / "leaderboard_6x6_200.csv",
        json_path=rr_dir / "summary_6x6_200.json",
        fig_path=PROJECT_ROOT / "results" / "figures" / "fig_round_robin_6x6_200.png",
        exp_title="Full_Round_Robin_6x6_200_Games_Per_Pair",
        total_pairs=15,
    )

    dm_specs = [
        ("M1_WL_L3_vs_L2", "Level3_AlphaBeta", "Level2_Heuristic", "Workload", "L3 max_nodes=4000 vs L2 1-ply"),
        ("M2_WL_L3_vs_L5", "Level3_AlphaBeta", "Level5_Supervised", "Workload", "L3 max_nodes=4000 vs L5 Policy-only"),
        ("M3_WL_L7_vs_L5", "Level7_GuidedMCTS", "Level5_Supervised", "Workload", "L7 500 sims vs L5 Policy-only"),
        ("M4_WL_L3_vs_L7", "Level3_AlphaBeta", "Level7_GuidedMCTS", "Workload", "L3 max_nodes=4000 vs L7 500 sims"),
        ("M5_TC_L3_vs_L2", "Level3_AlphaBeta", "Level2_Heuristic", "Time-Control", "Cùng 0.15s/nước (Time-Control)"),
        ("M6_TC_L3_vs_L7", "Level3_AlphaBeta", "Level7_GuidedMCTS", "Time-Control", "Cùng 0.15s/nước (Time-Control)"),
    ]
    dm_summaries = []
    for mid, ag_a, ag_b, mode, desc in dm_specs:
        p = dm_dir / f"{mid}_matches.jsonl"
        recs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()][:200]
        dm_summaries.append(summarize_matchup(mid, ag_a, ag_b, mode, desc, recs))

    dm_sum_path = dm_dir / "dual_mode_200_summary.json"
    old_dm = json.loads(dm_sum_path.read_text(encoding="utf-8")) if dm_sum_path.exists() else {}
    old_dm["matchups"] = dm_summaries
    dm_sum_path.write_text(json.dumps(old_dm, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_dual_mode_200(dm_summaries, PROJECT_ROOT / "results" / "figures" / "fig_dual_mode_200games.png")

    print("\n=== BẢNG XẾP HẠNG MỚI ROUND-ROBIN 7×7 (4.200 VÁN — 200 VÁN/CẶP) ===", flush=True)
    for i, r in enumerate(rows_7x7, 1):
        print(
            f"  #{i} {r['agent']:20s} | {r['wins']:4d}W-{r['draws']:3d}D-{r['losses']:4d}L | "
            f"{r['score_pct']:5.1f}% | Elo {r['elo']:6.1f} | Mean/P95 {r['mean_latency_ms']:5.1f}/{r['p95_latency_ms']:5.1f} ms",
            flush=True,
        )

    # 3. Chạy Ablation 2 (100 ván / mức, N_sim <= 800)
    run_ablation2_100games_up_to_800(l7_ckpt=l7_ckpt, l5_ckpt=l5_ckpt, stage_dir=stage_dir)
    print(f"\nHOÀN TẤT TOÀN BỘ SAU {(time.perf_counter()-t_all)/60.0:.1f} PHÚT!", flush=True)


if __name__ == "__main__":
    main()
