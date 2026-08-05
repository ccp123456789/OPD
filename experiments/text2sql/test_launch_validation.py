import pytest

from launch import ConfigError, _validate_teacher_batch_divisibility


@pytest.mark.parametrize("teacher_gpus", [1, 2, 4, 8])
def test_teacher_data_parallel_accepts_even_rollout_batches(teacher_gpus):
    _validate_teacher_batch_divisibility(
        {"requires_teacher": True},
        {"global_batch_size": 32},
        {"n": 4},
        {"teacher_gpus_per_node": teacher_gpus},
    )


def test_teacher_data_parallel_rejects_uneven_rollout_batches():
    with pytest.raises(ConfigError, match=r"32.*4.*128.*not divisible.*3"):
        _validate_teacher_batch_divisibility(
            {"requires_teacher": True},
            {"global_batch_size": 32},
            {"n": 4},
            {"teacher_gpus_per_node": 3},
        )


@pytest.mark.parametrize(
    ("rollout_n", "teacher_gpus", "message"),
    [(0, 2, "rollout.n"), (True, 2, "rollout.n"), (4, 0, "teacher_gpus_per_node")],
)
def test_teacher_data_parallel_rejects_nonpositive_or_boolean_counts(
    rollout_n, teacher_gpus, message
):
    with pytest.raises(ConfigError, match=message):
        _validate_teacher_batch_divisibility(
            {"requires_teacher": True},
            {"global_batch_size": 32},
            {"n": rollout_n},
            {"teacher_gpus_per_node": teacher_gpus},
        )


def test_non_teacher_method_does_not_require_teacher_layout():
    _validate_teacher_batch_divisibility(
        {"requires_teacher": False},
        {"global_batch_size": 32},
        {"n": 4},
        {"teacher_gpus_per_node": 0},
    )
