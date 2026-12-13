"""KITTI raw tracklet parsing: class mapping, frame expansion, velocities."""

import numpy as np

from pipeline.kitti_labels import load_tracklet_frames, parse_tracklets

TRACKLET_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>
<boost_serialization signature="serialization::archive" version="9">
<tracklets>
  <count>2</count>
  <item>
    <objectType>Van</objectType>
    <h>2.0</h><w>1.8</w><l>4.4</l>
    <first_frame>1</first_frame>
    <poses>
      <count>3</count>
      <item><tx>10.0</tx><ty>4.0</ty><tz>-1.7</tz><rx>0</rx><ry>0</ry><rz>0.5</rz></item>
      <item><tx>11.0</tx><ty>4.5</ty><tz>-1.7</tz><rx>0</rx><ry>0</ry><rz>0.5</rz></item>
      <item><tx>12.0</tx><ty>5.0</ty><tz>-1.7</tz><rx>0</rx><ry>0</ry><rz>0.5</rz></item>
    </poses>
  </item>
  <item>
    <objectType>Tram</objectType>
    <h>3.5</h><w>2.5</w><l>16.0</l>
    <first_frame>0</first_frame>
    <poses>
      <count>1</count>
      <item><tx>0</tx><ty>0</ty><tz>0</tz><rx>0</rx><ry>0</ry><rz>0</rz></item>
    </poses>
  </item>
</tracklets>
</boost_serialization>
"""


def _write_xml(tmp_path):
    p = tmp_path / "tracklet_labels.xml"
    p.write_text(TRACKLET_XML, encoding="utf-8")
    return p


def test_parse_maps_classes_and_skips_unsupported(tmp_path):
    tracklets = parse_tracklets(_write_xml(tmp_path))
    assert len(tracklets) == 1
    assert tracklets[0].cls == "car"
    np.testing.assert_allclose(tracklets[0].dims, [4.4, 1.8, 2.0])


def test_frames_expand_with_center_lift_and_velocity(tmp_path):
    frames = load_tracklet_frames(_write_xml(tmp_path), fps=10.0)
    assert sorted(frames) == [1, 2, 3]
    box = frames[1][0]
    np.testing.assert_allclose(box.center, [10.0, 4.0, -1.7 + 1.0])
    np.testing.assert_allclose(box.velocity, [10.0, 5.0])
    assert box.track_id == frames[3][0].track_id

