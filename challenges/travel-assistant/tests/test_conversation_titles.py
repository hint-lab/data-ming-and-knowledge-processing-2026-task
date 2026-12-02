import unittest
from unittest.mock import AsyncMock, patch

from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from server import orchestrator, storage


class ConversationTitleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.original = storage.engine
        storage.engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan = storage.create_plan({'name': '标题测试', 'destination': '杭州'})

    def tearDown(self):
        storage.engine.dispose()
        storage.engine = self.original

    def test_create_conversation_uses_short_normalized_title(self):
        conv = storage.create_conversation(self.plan.plan_id, '  这是一个   用于验证侧栏两行显示的超长对话标题  ')
        self.assertLessEqual(len(conv.title), 18)
        self.assertNotIn('  ', conv.title)

    async def test_first_message_automatically_names_default_conversation(self):
        conv = storage.create_conversation(self.plan.plan_id)
        with patch.object(orchestrator.retriever, 'index'), \
             patch.object(orchestrator.retriever, 'query', return_value=[]), \
             patch.object(orchestrator, 'parse_intent', new=AsyncMock(return_value=orchestrator.Intent(wants_itinerary=False))), \
             patch.object(orchestrator.llm, 'llm_ready', return_value=False):
            async for _ in orchestrator.handle_message(self.plan, conv, '请帮我安排一个包含很多细节和额外说明的杭州周末旅行计划'):
                pass
        title = storage.get_conversation(conv.conversation_id).title
        self.assertNotEqual(title, '新对话')
        self.assertLessEqual(len(title), 18)
        self.assertTrue(title.endswith('…'))


if __name__ == '__main__':
    unittest.main()
