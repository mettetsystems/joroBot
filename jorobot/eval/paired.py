"""The paired test — the judge's hard gate (paper Eq. 3).

Same problems, same seeds, answered with and without the candidate edit:

    d_i      = mean_j (g^1_ij - g^0_ij)      per-problem paired change
    delta^   = mean_i d_i                    overall paired change
    SE(delta) = sqrt( sum_i (d_i - delta)^2 / (m (m-1)) )

Accept only when delta > 0 and delta exceeds ``significance_threshold_se``
standard errors (default 2). Everything else withdraws.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PairedResult:
    delta: float                 # mean paired improvement
    se: float                    # standard error of the mean
    m: int                       # problems
    n: int                       # answers per problem
    t: float                     # delta / se (inf when se == 0)
    p_value: float | None        # two-sided, when scipy is available
    wrong_to_right: int = 0
    right_to_wrong: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def significant(self) -> bool:
        if self.m < 2:
            return False
        return self.delta > 0 and self.delta > 2.0 * self.se

    def as_dict(self) -> dict:
        return {
            "delta": round(self.delta, 4),
            "se": round(self.se, 4),
            "t": round(self.t, 4) if self.t == self.t else None,  # NaN guard
            "p_value": None if self.p_value is None else round(self.p_value, 5),
            "m": self.m,
            "n": self.n,
            "wrong_to_right": self.wrong_to_right,
            "right_to_wrong": self.right_to_wrong,
            **self.extra,
        }


def paired_test(
    grades_base: list[list[int]],
    grades_edit: list[list[int]],
) -> PairedResult:
    """grades_*[i][j] = grade of the j-th answer to problem i (0/1)."""
    if len(grades_base) != len(grades_edit):
        raise ValueError("paired test requires the same problems on both sides")

    m = len(grades_base)
    if m == 0:
        return PairedResult(0.0, 0.0, 0, 0, float("nan"))
    n = len(grades_base[0])
    for a, b in zip(grades_base, grades_edit):
        if len(a) != n or len(b) != n:
            raise ValueError("all problems must have the same number of answers")

    d = [
        sum(bj - aj for aj, bj in zip(a_row, b_row)) / n
        for a_row, b_row in zip(grades_base, grades_edit)
    ]
    delta = sum(d) / m
    if m > 1:
        var = sum((di - delta) ** 2 for di in d) / (m * (m - 1))
        se = var**0.5
    else:
        se = 0.0
    t = delta / se if se > 0 else (0.0 if delta == 0 else float("inf"))

    p_value: float | None = None
    try:
        from scipy import stats  # optional

        if se > 0 and m > 1:
            p_value = 2 * stats.t.sf(abs(t), df=m - 1)
    except ImportError:
        pass

    w2r = r2w = 0
    for a_row, b_row in zip(grades_base, grades_edit):
        for aj, bj in zip(a_row, b_row):
            if aj == 0 and bj == 1:
                w2r += 1
            elif aj == 1 and bj == 0:
                r2w += 1

    return PairedResult(delta, se, m, n, t, p_value, wrong_to_right=w2r, right_to_wrong=r2w)
