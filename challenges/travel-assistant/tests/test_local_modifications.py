import unittest
from unittest.mock import patch
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine
from server import storage, modifications


class LocalInsertionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.original = storage.engine
        storage.engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({'name': 'test', 'destination': '\u676d\u5dde'})
        self.conv = storage.create_conversation(self.plan.plan_id)
        self.nodes = []
        for i in range(3):
            c = storage.create_card({'plan_id': self.plan.plan_id, 'title': f'place{i}', 'type': 'attraction', 'day': 1, 'stay_minutes': 60, 'lat': 30.25, 'lng': 120.15})
            self.nodes.append({'node_id': f'n{i}', 'card_id': c.card_id, 'x': 100, 'y': i * 170})
        storage.save_canvas(self.plan.plan_id, self.nodes, [])
        async def route(*args):
            return {'duration_min': 10, 'distance_km': 1, 'steps_text': [], 'source_urls': []}
        self.mock = patch.object(modifications.amap, 'compute_route', side_effect=route)
        self.mock.start()
        demo = patch.object(modifications.searcher, 'MOCK_MODE', True)
        demo.start()
        self.addCleanup(demo.stop)

    def tearDown(self):
        self.mock.stop()
        storage.engine.dispose()
        storage.engine = self.original

    async def proposal(self):
        result, text = await modifications.propose(self.plan, '\u52a0\u4e00\u4e2a\u5496\u5561\u9986')
        self.assertIsNotNone(result)
        card, proposal = result
        storage.add_message(self.conv.conversation_id, 'assistant', {'text': text, 'card_ids': [card.card_id], 'proposal': proposal})
        return card

    async def test_confirm_only_and_idempotent(self):
        before = storage.get_canvas(self.plan.plan_id)
        card = await self.proposal()
        self.assertIn('\u5496\u5561', card.title)
        self.assertEqual(before, storage.get_canvas(self.plan.plan_id))
        self.assertTrue(modifications.pending(self.plan.plan_id))
        result = modifications.apply(self.plan.plan_id)
        self.assertEqual(len(result['nodes']), 4)
        self.assertTrue({n['node_id'] for n in before['nodes']}.issubset({n['node_id'] for n in result['nodes']}))
        self.assertEqual(result, modifications.apply(self.plan.plan_id))
        self.assertFalse(modifications.pending(self.plan.plan_id))
        proposal, _ = await modifications.propose(self.plan, '\u52a0\u4e00\u4e2a\u5496\u5561\u9986')
        self.assertIsNone(proposal)

    async def test_stale_canvas_rejected(self):
        await self.proposal()
        self.nodes[0]['y'] = 20
        storage.save_canvas(self.plan.plan_id, self.nodes, [])
        with self.assertRaises(ValueError):
            modifications.apply(self.plan.plan_id)

    async def test_old_demo_proposal_cannot_be_applied_in_live_mode(self):
        await self.proposal()
        before = storage.get_canvas(self.plan.plan_id)
        with patch.object(modifications.searcher, 'MOCK_MODE', False):
            self.assertFalse(modifications.pending(self.plan.plan_id))
            with self.assertRaisesRegex(ValueError, '演示地点'):
                modifications.apply(self.plan.plan_id)
        self.assertEqual(before, storage.get_canvas(self.plan.plan_id))

    async def test_no_time_keeps_original(self):
        self.plan.day_windows = [{'day': 1, 'start': '09:00', 'end': '10:00'}]
        result, _ = await modifications.propose(self.plan, '\u52a0\u4e00\u4e2a\u5496\u5561\u9986')
        self.assertIsNone(result)
        self.assertEqual(len(storage.get_canvas(self.plan.plan_id)['nodes']), 3)


if __name__ == '__main__':
    unittest.main()
