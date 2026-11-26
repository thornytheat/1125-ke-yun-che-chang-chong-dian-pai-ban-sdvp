import pytest

from depotload.traction_history.contracts import Scale, TractionLog
from depotload.range_regression.contracts import EnergyModel
from depotload.range_regression.review import review_models
from depotload.range_regression.service import replay_candidate_review


def make_model(slope, center, calibration=(1, 3, 7, 12)):
    return EnergyModel(tuple(slope), center,
                       Scale((40, 1, 4), (20, 1, 4), 30), tuple(calibration), 2.0, 4.5)


def journey(trip, distance_km, actual):
    # uphill 与温度取中性值，使标准化特征落在训练域内，不触发人工标记。
    return TractionLog(trip, 10, 60, 80, distance_km, 100, 15, 60, actual + 2, 2)


# 四个里程档各一列，保证任一里程档都有共同样本。
FOUR_BAND_TRIPS = [("S", 30, 100), ("M", 45, 100), ("H", 65, 100), ("L", 90, 100)]


def _entries(actuals):
    return [journey(trip, km, actual)
            for (trip, km, _), actual in zip(FOUR_BAND_TRIPS, actuals, strict=True)]


def test_adopt_when_mae_drops_and_no_band_shortfall_increase():
    champion = make_model((0.0, 0.0, 0.0), 100.0)
    candidate = make_model((0.0, 0.0, 0.0), 98.0)
    # 实耗均值偏向 98：新版中心更贴近均值，整体 MAE 下降且上界仍覆盖实耗、无少估。
    review = review_models(champion, candidate, _entries((97, 98, 98, 99)))
    assert review.adopted and review.selected == "新版"
    assert review.rows == 4
    assert review.candidate_mae < review.champion_mae
    assert all(band.eligible for band in review.bands)
    assert all(band.champion_mean_shortfall == 0 and band.candidate_mean_shortfall == 0
               for band in review.bands)


def test_reject_when_long_route_shortfall_grows_even_if_overall_mae_drops():
    champion = make_model((0.0, 0.0, 0.0), 100.0)
    candidate = make_model((0.0, 0.0, 0.0), 90.0)
    # 三列短途实耗贴近新版中心压低整体 MAE；长途实耗 110，新版少估扩大。
    review = review_models(champion, candidate, _entries((90, 90, 90, 110)))
    assert not review.adopted and review.selected == "旧版"
    assert review.candidate_mae < review.champion_mae
    long_band = next(band for band in review.bands if band.bucket == "≥ 75 km")
    assert long_band.candidate_mean_shortfall > long_band.champion_mean_shortfall
    assert "少估" in review.reason


def test_reject_when_overall_mae_does_not_improve():
    champion = make_model((0.0, 0.0, 0.0), 100.0)
    candidate = make_model((0.0, 0.0, 0.0), 100.0)
    review = review_models(champion, candidate, _entries((96, 98, 102, 104)))
    assert not review.adopted and review.selected == "旧版"
    assert review.candidate_mae == review.champion_mae
    assert "MAE" in review.reason


def test_missing_common_sample_in_any_band_keeps_champion():
    # 只有短途车次，其余三个里程档没有共同样本，按规则保留旧版。
    champion = make_model((0.0, 0.0, 0.0), 100.0)
    candidate = make_model((0.0, 0.0, 0.0), 98.0)
    entries = [journey("S1", 25, 99), journey("S2", 30, 99)]
    review = review_models(champion, candidate, entries)
    assert not review.adopted and review.selected == "旧版"
    assert [band.rows for band in review.bands] == [2, 0, 0, 0]
    assert "缺少共同样本" in review.reason


def test_empty_common_set_keeps_champion():
    champion = make_model((0.0, 0.0, 0.0), 100.0)
    # 无留出残差的新版对任何车次都打出人工标记，共同样本为空。
    candidate = make_model((0.0, 0.0, 0.0), 98.0, calibration=())
    review = review_models(champion, candidate, [journey("S1", 30, 99)])
    assert not review.adopted and review.selected == "旧版" and review.rows == 0
    assert review.excluded_trips == ("S1",)
    assert all(band.champion_mae is None and band.candidate_mae is None
               for band in review.bands)


def test_ood_trips_are_excluded_from_common_set():
    champion = make_model((0.0, 0.0, 0.0), 100.0)
    candidate = make_model((0.0, 0.0, 0.0), 98.0)
    # 距离 500 km 使标准化特征距离超域，两版均人工标记。
    review = review_models(champion, candidate, [journey("FAR", 500, 100)])
    assert review.rows == 0 and review.excluded_trips == ("FAR",)


def test_invalid_limits_rejected():
    champion = make_model((0.0, 0.0, 0.0), 100.0)
    candidate = make_model((0.0, 0.0, 0.0), 98.0)
    with pytest.raises(ValueError, match="分段"):
        review_models(champion, candidate, [], limits=(55, 35))
    with pytest.raises(ValueError, match="分段"):
        review_models(champion, candidate, [], limits=())


def _journal_row(trip, completed, booked, distance_km, gross):
    return dict(trip=trip, departed=completed - 30, completed=completed, booked=booked,
                distance_km=distance_km, uphill_m=60, outside_c=12, aux_minutes=60,
                gross_draw_kwh=gross, recovered_kwh=2)


def _synthetic_journal():
    rows = []
    bands_km = (28, 45, 65, 85)
    for i in range(30):
        completed = 100 + i * 15
        km = bands_km[i % 4]
        gross = 40 + km * 0.9 + (i % 5)
        rows.append(_journal_row(f"T{i:02d}", completed, completed + 20, km, gross))
    # 评审窗车次：新版截止后完结、回放时点前关账，四个里程档各一列。
    for i, km in enumerate(bands_km):
        completed = 610 + i * 15
        rows.append(_journal_row(f"E{i}", completed, completed + 20, km, 40 + km * 0.9))
    # 回放时点仍未关账：两个切窗都不得纳入训练。
    rows.append(_journal_row("OPEN", 680, 720, 45, 80))
    return rows


def test_replay_runs_on_four_band_common_set_and_is_reproducible():
    logs = _synthetic_journal()
    review = replay_candidate_review(logs, replay_at=700, candidate_train_end=600,
                                     champion_train_end=500)
    assert review.rows == 4 and review.excluded_trips == ()
    assert {band.bucket: band.rows for band in review.bands if band.eligible} == {
        "< 35 km": 1, "< 55 km": 1, "< 75 km": 1, "≥ 75 km": 1}
    assert review == replay_candidate_review(logs, 700, 600, 500)


def test_replay_unbooked_trip_never_enters_training():
    from depotload.traction_history.chronology import operating_split
    logs = _synthetic_journal()
    for train_end in (500, 600):
        history = operating_split(logs, train_end, 700)
        assert "OPEN" in history.not_booked
        assert all(row.trip != "OPEN" for row in history.earlier)
        assert all(row.trip != "OPEN" for row in history.held_out)


def test_replay_without_evaluation_window_keeps_champion():
    logs = _synthetic_journal()
    # 把评审窗车次全部前移到新版截止之前，共同样本消失。
    for row in logs:
        if row["trip"].startswith("E"):
            row["completed"] = 590
            row["booked"] = 610
            row["departed"] = 560
    review = replay_candidate_review(logs, 700, 600, 500)
    assert not review.adopted and review.rows == 0


def test_replay_validates_clock_order():
    logs = _synthetic_journal()
    with pytest.raises(ValueError, match="评审时钟"):
        replay_candidate_review(logs, 600, 500, 500)
    with pytest.raises(ValueError, match="评审时钟"):
        replay_candidate_review(logs, 550, 600, 500)
