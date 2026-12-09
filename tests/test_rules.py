import pytest

from scenetrim import h3rules


def test_constants_match_the_trainer():
    assert h3rules.TRAIN_FRAMES == 22
    assert h3rules.AUDIO_TARGET_SAMPLES == 29600  # 37 latents x 800 samples at 32 kHz
    assert h3rules.AUDIO_TARGET_SECONDS == pytest.approx(0.925)
    # The exported clip must cover the audio window yet stay under the "trim it" warning length.
    assert h3rules.EXPORT_SECONDS > h3rules.AUDIO_TARGET_SECONDS
    assert h3rules.EXPORT_SECONDS < h3rules.TRAIN_SECONDS * h3rules.LONG_CLIP_FACTOR


@pytest.mark.parametrize(
    "aspect, expected",
    [
        ((16, 9), (1344, 768)),
        ((9, 16), (768, 1344)),
        ((1, 1), (768, 768)),
        ((4, 3), (1024, 768)),
        ((3, 2), (1152, 768)),
        ((21, 9), (1536, 672)),
        ((1920, 1080), (1344, 768)),
        ((1600, 900), (1344, 768)),
    ],
)
def test_canvas(aspect, expected):
    width, height = h3rules.canvas_for_aspect(*aspect)
    assert (width, height) == expected
    assert width % 32 == 0 and height % 32 == 0
    assert width * height <= h3rules.MAX_PIXELS


def test_canvas_refuses_extreme_shapes():
    with pytest.raises(ValueError):
        h3rules.canvas_for_aspect(5, 1)
    with pytest.raises(ValueError):
        h3rules.canvas_for_aspect(1, 5)


def test_closest_preset():
    assert h3rules.closest_preset(1920, 1080) == "16:9"
    assert h3rules.closest_preset(1080, 1920) == "9:16"
    assert h3rules.closest_preset(1000, 1000) == "1:1"
    assert h3rules.closest_preset(1440, 1080) == "4:3"


def test_cover_crop_box_is_centred_and_inside():
    x, y, w, h = h3rules.cover_crop_box(1920, 1080, 768, 1344)  # landscape source, portrait canvas
    assert h == pytest.approx(1080) and y == pytest.approx(0)
    assert w == pytest.approx(1080 * 768 / 1344)
    assert x == pytest.approx((1920 - w) / 2)


def test_db_conversion_round_trip():
    assert h3rules.peak_to_db(h3rules.db_to_peak(-60)) == pytest.approx(-60)
    assert h3rules.peak_to_db(h3rules.SILENT_PEAK) == pytest.approx(-80)
