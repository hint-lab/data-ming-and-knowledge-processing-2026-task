import unittest
from functools import partial
from unittest.mock import AsyncMock, patch

import httpx
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine
from fastapi import HTTPException
from server import storage, amap, mapview, main, orchestrator
from server import inspiration_storage as inspiration_db
from server.schemas import RouteRequest


class TransportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.old = storage.engine
        storage.engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({'name': 'isolated', 'destination': '上海'})
        self.cards = [storage.create_card({'plan_id': self.plan.plan_id, 'title': str(i), 'type': 'attraction',
                      'lat': 31.23, 'lng': lng, 'day': 1, 'stay_minutes': 30}) for i, lng in enumerate([121.47, 121.475, 121.52])]

    def tearDown(self):
        storage.engine.dispose()
        storage.engine = self.old

    async def test_auto_mixed_modes_manual_change_and_canvas_restore(self):
        async def real(a, b, mode):
            self.assertEqual(a['city'], '上海')
            return {'distance_km': 1, 'duration_min': {'walk': 10, 'transit': 25, 'drive': 8}[mode], 'steps_text': [], 'mode': mode}
        async def request(i, mode='auto'):
            return await main.create_route(RouteRequest(plan_id=self.plan.plan_id, from_card_id=self.cards[i].card_id,
                                                       to_card_id=self.cards[i+1].card_id, mode=mode, user_selected=True))
        with patch.object(amap, 'compute_route', side_effect=real), patch.object(main.retriever, 'index'):
            first, second = await request(0), await request(1)
            self.assertEqual([first['mode'], second['mode']], ['walk', 'transit'])
            changed = await request(0, 'drive')
            self.assertTrue(changed['mode_user_confirmed'])
            auto = await request(0)
            self.assertFalse(auto['mode_user_confirmed'])
        nodes = [{'node_id': str(i), 'card_id': c.card_id, 'x': 0, 'y': i*200} for i, c in enumerate(self.cards)]
        edges = [{'edge_id': str(i), 'from_node_id': str(i), 'to_node_id': str(i+1), 'route_id': r['route_id']}
                 for i, r in enumerate([changed, second])]
        storage.save_canvas(self.plan.plan_id, nodes, edges)
        self.assertEqual(storage.get_canvas(self.plan.plan_id)['edges'], edges)
        geometry = {'polyline': [[31.23,121.47],[31.23,121.52]], 'distance_km':99, 'duration_min':999,
                    'steps_text': [], 'provider': 'osrm'}
        with patch.object(mapview, 'ROUTE_ENABLED', True), \
             patch.object(mapview.httpx, 'AsyncClient', partial(httpx.AsyncClient, trust_env=False)), \
             patch.object(mapview, 'fetch_route', new=AsyncMock(return_value=geometry)) as fetch:
            result = await mapview.build_map(self.plan.plan_id)
        self.assertEqual([c.args[3] for c in fetch.await_args_list], ['drive', 'transit'])
        self.assertEqual([s['duration_min'] for s in result['segments']], [8,25])
        self.assertEqual(result['mode'], 'mixed')
        _, facts = await orchestrator.build_suggestions(self.plan.plan_id)
        self.assertIn('已连接交通33分钟', facts)

    async def test_saved_transit_geometry_refresh_preserves_canvas_and_duration(self):
        origin, destination = self.cards[:2]
        nodes = [{'node_id': str(i), 'card_id': card.card_id, 'x': 0, 'y': 200 * i}
                 for i, card in enumerate((origin, destination))]
        with inspiration_db.transaction() as session:
            route = storage.RouteCard(plan_id=self.plan.plan_id, from_card_id=origin.card_id,
                                      to_card_id=destination.card_id, from_name=origin.title,
                                      to_name=destination.title, mode='transit', distance_km=1, duration_min=25)
            session.add(route)
            session.flush()
            route_id = route.route_id
            inspiration_db.put(session, self.plan.plan_id, 'route_meta', {
                'from_poi_id': 'start', 'to_poi_id': 'end', 'provenance': 'amap',
                'polyline': [[121.47, 31.23], [121.60, 31.28]],
            }, route_id)
        edges = [{'edge_id': 'edge', 'from_node_id': '0', 'to_node_id': '1', 'route_id': route_id}]
        storage.save_canvas(self.plan.plan_id, nodes, edges)
        parts = [[[121.47, 31.23], [121.472, 31.23]], [[121.474, 31.23], [121.475, 31.23]]]
        real = AsyncMock(return_value={'provenance': 'amap', 'duration_min': 32,
                                      'distance_km': 2, 'polyline_parts': parts})
        with patch.object(mapview, 'ROUTE_ENABLED', True), \
             patch.object(mapview, 'TILE_COORD', 'wgs84'), \
             patch.object(mapview.httpx, 'AsyncClient', partial(httpx.AsyncClient, trust_env=False)), \
             patch.object(amap, 'compute_route', real):
            result = await mapview.build_map(self.plan.plan_id)
            await mapview.build_map(self.plan.plan_id)
        real.assert_awaited_once()
        self.assertEqual(storage.get_canvas(self.plan.plan_id)['edges'], edges)
        segment, = result['segments']
        self.assertEqual(segment['duration_min'], 25)
        self.assertEqual(segment['polyline'], [])
        expected = [[[round(n, 6) for n in mapview.gcj02_to_wgs84(lat, lng)] for lng, lat in part]
                    for part in parts]
        self.assertEqual(segment['polyline_parts'], expected)

    def test_transit_parts_follow_segment_order_and_keep_gaps(self):
        segments = [
            {'walking': {'steps': [{'polyline': '121.47,31.23;121.471,31.23'},
                                   {'polyline': '121.471,31.23;121.472,31.23'}]},
             'bus': {'buslines': [{'polyline': '121.473,31.23;121.50,31.24'},
                                  {'polyline': '121.473,31.23;121.60,31.27'}]}},
            {'walking': {'steps': [{'polyline': '121.501,31.24;121.502,31.24'}]}, 'bus': []},
        ]
        self.assertEqual(amap._transit_parts(segments), [
            [[121.47, 31.23], [121.471, 31.23], [121.472, 31.23]],
            [[121.473, 31.23], [121.50, 31.24]],
            [[121.501, 31.24], [121.502, 31.24]],
        ])

    async def test_foreign_card_rejected_before_provider_call(self):
        other = storage.create_plan({'name':'other'})
        with self.assertRaises(HTTPException) as caught:
            await main.create_route(RouteRequest(plan_id=other.plan_id, from_card_id=self.cards[0].card_id, to_card_id=self.cards[1].card_id))
        self.assertEqual(caught.exception.status_code, 404)

    def test_recommendation_distance_bands(self):
        start={'lat':30, 'lng':120}
        self.assertEqual(amap.recommended_mode(start, {'lat':30.001,'lng':120}), 'walk')
        self.assertEqual(amap.recommended_mode(start, {'lat':30.05,'lng':120}), 'transit')
        self.assertEqual(amap.recommended_mode(start, {'lat':31,'lng':120}), 'drive')


if __name__ == '__main__': unittest.main()
