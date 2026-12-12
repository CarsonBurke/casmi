import numpy as np

from casmi.inverse import analog_memory_exchange as feature


def test_h_assignment_is_per_peak_and_carrier():
    x = np.zeros((2, feature.PEAKS, 16), np.float32)
    x[:, :2, :4] = [100, 50, 150, 1]
    channels = np.zeros(x.shape[:2], np.uint8)
    channels[:, 0] = 1
    channels[:, 1] = 17
    events = np.array(
        [
            [0, 0, 0, 5, 0, 0, 0, 0],
            [0, 0, 0, 5, 0, 0, 0, 0],
            [1, 0, 0, 12, 0, 0, 0, 0],
            [1, 0, 0, 12, 0, 0, 0, 0],
        ],
        np.uint8,
    )
    two = np.array([[0, 5, 0, 1, 0, 0, 0, 0]], np.uint8)
    field = feature.measure(
        np.array([[1, -1], [0, -1]]),
        x,
        channels,
        np.array([0, 3, 3, 4, 4]),
        events,
        np.zeros(4, np.uint8),
        np.array([0, 1, 1, 1, 1]),
        two,
        np.ones(1, np.uint8),
        1,
        2,
    )[0]
    full, partial = field[1], field[0]
    np.testing.assert_allclose(full, [1, 1, 1, 0.5, 0.5, 0, 0, 0.5, 0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    assert partial[3] == partial[12] == partial[14] == partial[15] == 0.5
    assert partial[13] == 0


def test_unresolved_channel_rejected_even_with_perfect_mass():
    best = np.zeros((1, 16))
    event = np.array([[0, 0, 0, 5, 0, 0, 0, 0]], np.uint8)
    feature._events(
        0,
        np.array([[80, 20, 100, 1]], np.float32),
        np.array([16], np.uint8),
        np.array([0, 1]),
        event,
        np.array([0], np.uint8),
        False,
        best,
    )
    assert not best.any()
