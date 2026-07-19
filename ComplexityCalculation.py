from math import log, sqrt
import os

import pandas as pd
import pyodbc
import sqlalchemy as sa


def cumulative_to_probabilities(cumulative):
    """
    Convert cumulative top-N probabilities to individual move probabilities.

    Example:
        [0.45, 0.54, 0.65, 0.78, 0.87]

    becomes

        [0.45, 0.09, 0.11, 0.13, 0.09]
    """

    probabilities = [cumulative[0]]

    for i in range(1, len(cumulative)):
        probabilities.append(cumulative[i] - cumulative[i - 1])

    return probabilities


def calculate_complexity(position, alpha=0.80):
    """
    Calculate the complexity of a position.

    Complexity is primarily driven by:
        1. How evenly players distribute among the engine's top moves.
        2. How often players fail to find one of the engine's top five moves.

    Parameters
    ----------
    position :
        [
            [GameID, MoveNumber, ColorID],
            [eval1, eval2, eval3, eval4, eval5],
            [cum1, cum2, cum3, cum4, cum5]
        ]

    alpha :
        Weight given to entropy.
        (1-alpha) is given to missing the top five.
    """

    # gameInfo = position[0]
    # evaluations = position[1]
    cumulative = position[2]

    # Convert cumulative probabilities to individual probabilities.
    probabilities = cumulative_to_probabilities(cumulative)

    # Probability that a player chose one of the engine's top five moves.
    p5 = sum(probabilities)

    if p5 <= 0:
        return 0.0

    # ---------------------------------------------
    # Practical difficulty
    # ---------------------------------------------

    # Fraction of players that missed the engine's top five.
    # M = max(0.0, min(1.0, 1.0 - p5))
    M = sqrt(max(0.0, 1.0 - p5))

    # ---------------------------------------------
    # Normalize probabilities
    # ---------------------------------------------

    weights = [p / p5 for p in probabilities]

    # ---------------------------------------------
    # Entropy
    # ---------------------------------------------

    entropy = 0.0

    for w in weights:
        if w > 0:
            entropy -= w * log(w)

    U = entropy / log(len(weights))

    # ---------------------------------------------
    # Final complexity
    # ---------------------------------------------

    complexity = alpha * U + (1.0 - alpha) * M

    return max(0.0, min(1.0, complexity))


def get_positions() -> list[list[list]]:
    conn_str = os.getenv('ConnectionStringOdbcRelease')
    connection_url = sa.engine.URL.create(
        drivername='mssql+pyodbc',
        query={"odbc_connect": conn_str}
    )
    engine = sa.create_engine(connection_url)

    qry_text = """
SELECT
    m.GameID
    ,m.MoveNumber
    ,m.ColorID
    ,m.T1_Eval_POV
    ,m.T2_Eval_POV
    ,m.T3_Eval_POV
    ,m.T4_Eval_POV
    ,m.T5_Eval_POV
    ,sp.T1
    ,sp.T2
    ,sp.T3
    ,sp.T4
    ,sp.T5
    ,sp.MovesAnalyzed

FROM ChessWarehouse.lake.Moves AS m
INNER JOIN ChessWarehouse.lake.Games AS g ON m.GameID = g.GameID
    AND g.SourceID IN (1, 2)
    --AND g.GameDate < '2023-01-01'
    --AND g.GameDate BETWEEN '2023-01-01' AND '2024-12-31'
    --AND g.GameDate >= '2025-01-01'
INNER JOIN ChessWarehouse.dim.TimeControlDetail AS td ON g.TimeControlDetailID = td.TimeControlDetailID
    --AND td.TimeControlID = 4
LEFT JOIN ChessWarehouse.fact.EvaluationSplitsNew AS sp ON (CASE g.SourceID WHEN 1 THEN 3 WHEN 2 THEN 4 ELSE g.SourceID END) = sp.SourceID
    AND (CASE g.SourceID WHEN 1 THEN 5 ELSE td.TimeControlID END) = sp.TimeControlID
    AND m.T1_EvaluationGroupID = sp.EvaluationGroupID_T1
    AND m.T2_EvaluationGroupID = sp.EvaluationGroupID_T2
    AND m.T3_EvaluationGroupID = sp.EvaluationGroupID_T3
    AND m.T4_EvaluationGroupID = sp.EvaluationGroupID_T4
    AND m.T5_EvaluationGroupID = sp.EvaluationGroupID_T5

WHERE m.MoveScored = 1
"""

    positions = []
    # position = [
    #     [-0.01, -0.28, -0.44, -0.46, -0.50],
    #     [0.296320, 0.471111, 0.589620, 0.681265, 0.750066]
    # ]
    # positions.append(position)

    df = pd.read_sql(qry_text, engine)
    positions = [
        [
            [r.GameID, r.MoveNumber, r.ColorID],
            [r.T1_Eval_POV, r.T2_Eval_POV, r.T3_Eval_POV, r.T4_Eval_POV, r.T5_Eval_POV],
            [r.T1, r.T2, r.T3, r.T4, r.T5],
        ]
        for r in df.itertuples(index=False)
    ]

    return positions


def main():
    output_file = r'C:\Users\eehunt\code\ComplexityOutput_Source1-2.csv'
    write_file = True

    if write_file:
        f = open(output_file, 'w')
        # header = 'GameID,MoveNumber,ColorID,T1_Eval,T2_Eval,T3_Eval,T4_Eval,T5_Eval,T1_Pcnt,T2_Pcnt,T3_Pcnt,T4_Pcnt,T5_Pcnt,Complexity\n'
        header = 'GameID,MoveNumber,ColorID,Complexity\n'
        f.write(header)

    positions = get_positions()
    total = len(positions)
    print(f'Number of positions: {total}')
    ctr = 0
    for position in positions:
        score = calculate_complexity(position)
        if write_file:
            line = f'{position[0][0]},{position[0][1]},{position[0][2]},'
            # line += f'{position[1][0]},{position[1][1]},{position[1][2]},{position[1][3]},{position[1][4]},'
            # line += f'{position[2][0]},{position[2][1]},{position[2][2]},{position[2][3]},{position[2][4]},'
            line += str(score)
            f.write(line + '\n')
        else:
            print(f'Complexity = {score:.4f}')
        ctr += 1
        if ctr % 10000 == 0:
            print(f'Completed {ctr} / {total} ({100*ctr/total:.2f}%)')

    if write_file:
        f.close()


if __name__ == '__main__':
    main()
