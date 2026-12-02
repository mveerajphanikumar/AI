import math
from typing import List, Optional, Tuple

HUMAN = "O"
AI = "X"
EMPTY = " "


def print_board(board: List[str]) -> None:
    """Display the 3x3 Tic-Tac-Toe board with cell indices (0-8) as a reference."""
    print()
    for r in range(3):
        row_cells = []
        for c in range(3):
            idx = r * 3 + c
            val = board[idx] if board[idx] != EMPTY else str(idx)
            row_cells.append(val)
        print(f"  {row_cells[0]} | {row_cells[1]} | {row_cells[2]}")
        if r < 2:
            print("  ---------")
    print()


def check_winner(board: List[str]) -> Optional[str]:
    """Return 'X' if AI wins, 'O' if Human wins, 'DRAW' if full, or None if ongoing."""
    win_lines = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),  # Rows
        (0, 3, 6), (1, 4, 7), (2, 5, 8),  # Columns
        (0, 4, 8), (2, 4, 6),             # Diagonals
    ]
    for a, b, c in win_lines:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]

    if EMPTY not in board:
        return "DRAW"

    return None


def get_available_moves(board: List[str]) -> List[int]:
    """Return indices of all empty cells."""
    return [i for i, cell in enumerate(board) if cell == EMPTY]


def minimax(
    board: List[str],
    depth: int,
    is_maximizing: bool,
    stats: dict,
) -> int:
    """Pure Minimax evaluation without pruning."""
    stats["nodes"] += 1
    winner = check_winner(board)

    if winner == AI:
        return 10 - depth
    if winner == HUMAN:
        return depth - 10
    if winner == "DRAW":
        return 0

    if is_maximizing:
        best_score = -math.inf
        for move in get_available_moves(board):
            board[move] = AI
            score = minimax(board, depth + 1, False, stats)
            board[move] = EMPTY
            best_score = max(best_score, score)
        return int(best_score)
    else:
        best_score = math.inf
        for move in get_available_moves(board):
            board[move] = HUMAN
            score = minimax(board, depth + 1, True, stats)
            board[move] = EMPTY
            best_score = min(best_score, score)
        return int(best_score)


def alpha_beta(
    board: List[str],
    depth: int,
    alpha: float,
    beta: float,
    is_maximizing: bool,
    stats: dict,
) -> int:
    """Minimax enhanced with Alpha-Beta pruning."""
    stats["nodes"] += 1
    winner = check_winner(board)

    if winner == AI:
        return 10 - depth
    if winner == HUMAN:
        return depth - 10
    if winner == "DRAW":
        return 0

    if is_maximizing:
        best_score = -math.inf
        for move in get_available_moves(board):
            board[move] = AI
            score = alpha_beta(board, depth + 1, alpha, beta, False, stats)
            board[move] = EMPTY
            best_score = max(best_score, score)
            alpha = max(alpha, best_score)
            if beta <= alpha:
                stats["prunes"] += 1
                break  # Beta cut-off
        return int(best_score)
    else:
        best_score = math.inf
        for move in get_available_moves(board):
            board[move] = HUMAN
            score = alpha_beta(board, depth + 1, alpha, beta, True, stats)
            board[move] = EMPTY
            best_score = min(best_score, score)
            beta = min(beta, best_score)
            if beta <= alpha:
                stats["prunes"] += 1
                break  # Alpha cut-off
        return int(best_score)


def best_move_minimax(board: List[str]) -> Tuple[int, dict]:
    """Select optimal move for AI using standard Minimax."""
    best_score = -math.inf
    chosen_move = -1
    stats = {"nodes": 0, "prunes": 0}

    for move in get_available_moves(board):
        board[move] = AI
        score = minimax(board, 0, False, stats)
        board[move] = EMPTY
        if score > best_score:
            best_score = score
            chosen_move = move

    return chosen_move, stats


def best_move_alpha_beta(board: List[str]) -> Tuple[int, dict]:
    """Select optimal move for AI using Alpha-Beta pruning."""
    best_score = -math.inf
    alpha = -math.inf
    beta = math.inf
    chosen_move = -1
    stats = {"nodes": 0, "prunes": 0}

    for move in get_available_moves(board):
        board[move] = AI
        score = alpha_beta(board, 0, alpha, beta, False, stats)
        board[move] = EMPTY
        if score > best_score:
            best_score = score
            chosen_move = move
        alpha = max(alpha, best_score)

    return chosen_move, stats


def compare_algorithms(board: List[str]) -> None:
    """Compare Minimax vs. Alpha-Beta pruning on a given board state."""
    mm_move, mm_stats = best_move_minimax(board[:])
    ab_move, ab_stats = best_move_alpha_beta(board[:])

    print("Algorithm Comparison on Current Board:")
    print(f"  Minimax      -> Move: {mm_move}, Nodes Evaluated: {mm_stats['nodes']}")
    print(
        f"  Alpha-Beta   -> Move: {ab_move}, Nodes Evaluated: {ab_stats['nodes']}, "
        f"Branches Pruned: {ab_stats['prunes']}"
    )


def play_game(use_alpha_beta: bool = True) -> None:
    """Interactive CLI match: Human ('O') vs. AI ('X')."""
    board = [EMPTY] * 9
    mode_name = "Alpha-Beta Pruning" if use_alpha_beta else "Standard Minimax"
    print(f"Starting Tic-Tac-Toe! You are '{HUMAN}', AI ('{AI}') uses {mode_name}.")
    print("Enter a number from 0 to 8 to place your mark.")

    # Compare both algorithms on the opening empty board once
    compare_algorithms(board)

    human_turn = True
    while True:
        print_board(board)
        status = check_winner(board)
        if status is not None:
            if status == "DRAW":
                print("Result: It's a draw!")
            elif status == AI:
                print("Result: AI ('X') wins!")
            else:
                print("Result: You ('O') win!")
            break

        if human_turn:
            valid_moves = get_available_moves(board)
            while True:
                try:
                    choice = int(input(f"Your move {valid_moves}: "))
                    if choice in valid_moves:
                        board[choice] = HUMAN
                        break
                    print("Invalid cell. Choose an available number.")
                except ValueError:
                    print("Please enter a valid integer.")
            human_turn = False
        else:
            if use_alpha_beta:
                move, stats = best_move_alpha_beta(board)
            else:
                move, stats = best_move_minimax(board)
            board[move] = AI
            print(
                f"AI plays position {move} "
                f"(Nodes: {stats['nodes']}, Pruned: {stats['prunes']})"
            )
            human_turn = True


if __name__ == "__main__":
    play_game(use_alpha_beta=True)
