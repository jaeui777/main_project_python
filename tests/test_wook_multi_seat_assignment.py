"""Single-seat assignment errors must not claim multiple occupied bays."""
from dataclasses import replace
import json
import unittest

from Service import wook_live_models as models
from Service import wook_live_parking_service as parking
from Service.analysis_video_export_service import _EntryTimelinePlayer


class MultiSeatAssignmentTest(unittest.TestCase):
    def setUp(self):
        self.context = {'zone_id': 1, 'seats': [
            {'seat_id': 5, 'seat_no': 'B-05', 'polygon': [[0,0],[.4,0],[.4,.5],[0,.5]]},
            {'seat_id': 6, 'seat_no': 'B-06', 'polygon': [[0,.5],[.4,.5],[.4,1],[0,1]]},
        ]}
        context = models.parse_live_parking_context(json.dumps(self.context))
        self.seats = models.resolve_live_parking_seats(context, 1000, 1000)
        self.config = replace(models.DEFAULT_LIVE_PARKING_CONFIG, reject_multi_seat_assignment=True)

    def test_actual_geometry_rejects_ambiguous_assignment_but_keeps_single_bay(self):
        box = (100,400,300,600)
        self.assertEqual(parking._decide_geometry_parking_candidate(
            box, self.seats, 1000, 1000, self.config), ('PARKING_ERROR', ()))
        self.assertEqual(parking._decide_geometry_parking_candidate(
            box, self.seats, 1000, 1000, models.DEFAULT_LIVE_PARKING_CONFIG), ('WRONG_PARKING', (5,6)))
        self.assertEqual(parking._decide_geometry_parking_candidate(
            (100,100,300,300), self.seats, 1000, 1000, self.config), ('PARKED', (5,)))

    def test_error_waits_for_stop_confirmation_and_clears_previous_assignment(self):
        vehicle = parking._LiveTrackedVehicle('v-1',1,1,0,0,0,(100,400,300,600),
                                              confirmed_status='PARKED', confirmed_seat_ids=(5,))
        self.assertFalse(parking._update_vehicle_parking_state(vehicle, 'PARKING_ERROR', (), 1, self.config))
        self.assertFalse(parking._update_vehicle_parking_state(vehicle, 'PARKING_ERROR', (), 2.5, self.config))
        self.assertTrue(parking._update_vehicle_parking_state(vehicle, 'PARKING_ERROR', (), 3, self.config))
        self.assertEqual(vehicle.confirmed_status, 'PARKING_ERROR')
        self.assertEqual(vehicle.confirmed_seat_ids, ())
        self.assertFalse(parking._update_vehicle_parking_state(vehicle, 'NOT_PARKED', (), 3.5, self.config))
        self.assertTrue(parking._update_vehicle_parking_state(vehicle, 'NOT_PARKED', (), 4.5, self.config))

    def test_error_overlay_does_not_fill_candidate_bays_or_show_their_numbers(self):
        raw = {'layout': self.context, 'frames': [
            {'frame_index': 0, 'pts_ms': 0, 'tracks': [
                {'track_id':'1', 'analysis_vehicle_id':'v-1', 'bbox':[.1,.4,.3,.6],
                 'parking_status':'PARKING_ERROR', 'seat_ids':[], 'seat_nos':[]},
            ]},
        ]}
        scene = _EntryTimelinePlayer(raw).scene_at(0)
        self.assertEqual(scene.tracks[0].badge_text, '추적 ID: 1 / 오류 처리됨')
        self.assertEqual(scene.tracks[0].stroke_rgb, (239,68,68))
        self.assertTrue(all(s.fill_rgba == (148,163,184,36) for s in scene.seats))


if __name__ == '__main__':
    unittest.main()
