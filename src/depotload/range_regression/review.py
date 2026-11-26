from dataclasses import dataclass
from math import fsum

from .contracts import EnergyModel
from .fitting import forecast
from .validation import floor_case


@dataclass(frozen=True, slots=True)
class BandReview:
    bucket: str
    rows: int
    champion_mae: float | None
    candidate_mae: float | None
    champion_mean_shortfall: float | None
    candidate_mean_shortfall: float | None
    eligible: bool


@dataclass(frozen=True, slots=True)
class ModelReview:
    adopted: bool
    selected: str
    reason: str
    rows: int
    champion_mae: float | None
    candidate_mae: float | None
    excluded_trips: tuple[str, ...]
    bands: tuple[BandReview, ...]

    def evidence(self) -> list[dict]:
        rows = [{
            "评审结论": "启用新版" if self.adopted else "保留旧版",
            "选用版本": self.selected,
            "共同车次": self.rows,
            "旧版整体 MAE": self.champion_mae,
            "新版整体 MAE": self.candidate_mae,
            "判定说明": self.reason,
        }]
        for band in self.bands:
            rows.append({
                "里程档": band.bucket,
                "共同车次": band.rows,
                "旧版 MAE": band.champion_mae,
                "新版 MAE": band.candidate_mae,
                "旧版平均少估": band.champion_mean_shortfall,
                "新版平均少估": band.candidate_mean_shortfall,
                "纳入评审": band.eligible,
            })
        for trip in self.excluded_trips:
            rows.append({"未纳入共同车次": trip})
        return rows


def _shortfall(actual: float, prediction) -> float:
    # 少估量按实际净耗电高出补电估算上界的部分计，非少估车次记零。
    return max(0.0, actual - prediction.route_kwh)


def _common_rows(champion: EnergyModel, candidate: EnergyModel, entries,
                 limits: tuple[int, ...]):
    """回放时点筛选：两版都能给出可放行预测的核实车次，按里程档归集。"""
    grouped: dict[str, list] = {
        **{f"< {limit} km": [] for limit in limits},
        f"≥ {limits[-1]} km": [],
    }
    excluded = []
    for entry in entries:
        champion_guess = forecast(champion, entry.features)
        candidate_guess = forecast(candidate, entry.features)
        # 任一版本人工标记（工况超域或留出不足）即不属共同可预测车次。
        if champion_guess.flags or candidate_guess.flags:
            excluded.append(entry.trip)
            continue
        grouped[floor_case(entry, limits)].append((entry, champion_guess, candidate_guess))
    return grouped, tuple(sorted(excluded))


def review_models(champion: EnergyModel, candidate: EnergyModel, entries,
                  limits: tuple[int, ...] = (35, 55, 75)) -> ModelReview:
    """同一批共同车次上比较新旧版本，决定下一班启用哪一版。

    启用新版需同时满足：整体平均绝对误差下降，且每个有共同样本的里程档
    平均少估量均不增加。任一里程档没有共同样本即评审失败、保留旧版。
    """
    if not limits or sorted(set(limits)) != list(limits) or limits[0] <= 0:
        raise ValueError("里程误差分段须严格递增")
    grouped, excluded = _common_rows(champion, candidate, entries, limits)
    bands = []
    for label, rows in grouped.items():
        if not rows:
            bands.append(BandReview(label, 0, None, None, None, None, False))
            continue
        champion_errors = [abs(entry.response - old.center_kwh) for entry, old, _ in rows]
        candidate_errors = [abs(entry.response - new.center_kwh) for entry, _, new in rows]
        champion_gaps = [_shortfall(entry.response, old) for entry, old, _ in rows]
        candidate_gaps = [_shortfall(entry.response, new) for entry, _, new in rows]
        bands.append(BandReview(
            label, len(rows),
            round(fsum(champion_errors) / len(rows), 4),
            round(fsum(candidate_errors) / len(rows), 4),
            round(fsum(champion_gaps) / len(rows), 4),
            round(fsum(candidate_gaps) / len(rows), 4),
            True,
        ))
    bands = tuple(bands)
    eligible_rows = [row for rows in grouped.values() for row in rows]
    total_rows = len(eligible_rows)
    if total_rows == 0:
        return ModelReview(False, "旧版", "没有两版均可预测的共同车次", 0,
                           None, None, excluded, bands)
    champion_mae = round(
        fsum(abs(entry.response - old.center_kwh) for entry, old, _ in eligible_rows)
        / total_rows, 4)
    candidate_mae = round(
        fsum(abs(entry.response - new.center_kwh) for entry, _, new in eligible_rows)
        / total_rows, 4)
    missing = [band.bucket for band in bands if not band.eligible]
    if missing:
        return ModelReview(
            False, "旧版", f"里程档缺少共同样本：{'、'.join(missing)}，保留旧版",
            total_rows, champion_mae, candidate_mae, excluded, bands)
    worse_bands = [band.bucket for band in bands
                   if band.candidate_mean_shortfall > band.champion_mean_shortfall]
    if candidate_mae >= champion_mae:
        return ModelReview(False, "旧版",
                           f"新版整体 MAE {candidate_mae} 未低于旧版 {champion_mae}，保留旧版",
                           total_rows, champion_mae, candidate_mae, excluded, bands)
    if worse_bands:
        return ModelReview(
            False, "旧版",
            f"里程档平均少估增加：{'、'.join(worse_bands)}，换版将导致少补电，保留旧版",
            total_rows, champion_mae, candidate_mae, excluded, bands)
    return ModelReview(True, "新版",
                       f"整体 MAE 由 {champion_mae} 降至 {candidate_mae}，各里程档少估均未增加",
                       total_rows, champion_mae, candidate_mae, excluded, bands)
