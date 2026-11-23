import json

from rocky.learn.record import caption_bar, write_index


def test_index_lists_every_video_with_its_outcome(tmp_path):
    d = tmp_path / "videos" / "01_box"
    d.mkdir(parents=True)
    ep = dict(file="setup_003_success.mp4", setup=3, success=True, start_dist_cm=9.1, final_dist_cm=0.4, final_tilt_deg=0.0,
              steps=150, object_half_size_cm=[1.8, 1.7, 2.5], mass_g=20, friction=0.62)
    (d / "episodes.json").write_text(json.dumps(dict(name="01_box", title="Box skill", note="86% on 200.", policy="runs/p.zip",
                                                      outcome_filter="success", tried=5, succeeded_among_tried=4, episodes=[ep])))
    text = write_index(tmp_path).read_text()
    assert "## Box skill" in text and "86% on 200." in text and "4 of the first 5 setups succeeded" in text
    assert "[setup_003_success.mp4](videos/01_box/setup_003_success.mp4) | 3 | success | 9.1 cm | 0.4 cm" in text
    assert caption_bar("hello", 960).shape == (40, 960, 3)
