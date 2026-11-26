"""
tests/test_batched_gpu_runner.py
Kiểm thử đơn vị cho Multi-Game Batched GPU Match Runner (chess_ai/arena/batched_gpu_runner.py).
"""

import chess

from chess_ai.arena.batched_gpu_runner import _extract_reversible_history, run_batched_gpu_series


def test_extract_reversible_history_preserves_repetition():
    b = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
        b.push_uci(uci)
    base_fen, tail = _extract_reversible_history(b)
    reconstructed = chess.Board(base_fen)
    for u in tail:
        reconstructed.push_uci(u)
    assert reconstructed.fen() == b.fen()
    assert reconstructed.is_repetition(2)


def test_batched_gpu_runner_smoke():
    summary = run_batched_gpu_series(
        puct_checkpoint="checkpoints/best_model.pt",
        opponent_id="level1",
        openings_fens=[chess.STARTING_FEN],
        puct_simulations=8,
        leaf_batch_per_game=4,
        concurrent_games=2,
        cpu_workers=1,
        opponent_workload=None,
        max_plies=16,
        seeds=(42,),
        device_str="cpu",
    )
    assert summary["games"] == 2
    assert len(summary["records"]) == 2
    assert summary["wins"] + summary["draws"] + summary["losses"] == 2
