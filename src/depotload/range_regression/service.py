from math import fsum
from ..traction_history.chronology import operating_split
from .fitting import finite_sample_band, forecast, train
from .contracts import ResidualScore
from .review import ModelReview, review_models

def recalibrate(history, ridge=2.0):
    return train(history, ridge)

def estimate_vehicle(model, route_km, estimated_climb, ambient_c, drive_minutes):
    recovery = max(0.0, 15 - ambient_c) * drive_minutes / 60
    return forecast(model, (route_km, estimated_climb / 100, recovery))

def calibration_summary(model, history) -> ResidualScore:
    observed = len(history.held_out)
    if not observed:
        return ResidualScore.empty()
    pad = finite_sample_band(model.calibration, .8)
    errors = [abs(record.response - model.predict_center(record.features))
              for record in history.held_out]
    covered = sum(error <= pad for error in errors) if pad is not None else 0
    return ResidualScore(round(fsum(errors) / observed, 3),
                         covered / observed if pad is not None else None, observed, covered)


def replay_candidate_review(logs, replay_at: int, candidate_train_end: int,
                            champion_train_end: int, limits=(35, 55, 75)) -> ModelReview:
    """回放发车时点的新旧版本评审。

    两版模型各自只看其训练截止前完结且已关账的样本；replay_at 仍未关账的
    样本在两个切窗中都进 not_booked，不进训练，杜绝未来信息。评审车次限定
    新版训练截止后才完结、且回放时点已关账的记录，对两版同为留出样本。
    """
    if champion_train_end >= candidate_train_end or candidate_train_end > replay_at:
        raise ValueError("评审时钟须满足旧版截止早于新版截止且不晚于回放时点")
    champion_history = operating_split(logs, champion_train_end, replay_at)
    candidate_history = operating_split(logs, candidate_train_end, replay_at)
    champion_model = train(champion_history)
    candidate_model = train(candidate_history)
    verified = [record for record in candidate_history.held_out
                if record.completed >= candidate_train_end and record.booked <= replay_at]
    return review_models(champion_model, candidate_model, verified, tuple(limits))
