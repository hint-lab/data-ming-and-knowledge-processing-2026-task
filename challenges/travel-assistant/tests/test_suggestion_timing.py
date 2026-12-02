import unittest
from unittest.mock import AsyncMock, patch
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine
from server import storage, orchestrator, llm, preferences


class SuggestionTimingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.old=storage.engine
        storage.engine=create_engine('sqlite://',connect_args={'check_same_thread':False},poolclass=StaticPool)
        SQLModel.metadata.create_all(storage.engine)
        self.plan=storage.create_plan({'name':'isolated','day_windows':[{'day':1,'start':'09:00','end':'13:00'}]})
        self.cards=[storage.create_card({'plan_id':self.plan.plan_id,'title':str(i),'type':'attraction','day':1,'stay_minutes':100,'interest_data':{'features':{'art':1},'source':'test'}}) for i in range(2)]
        self.nodes=[{'node_id':'n'+str(i),'card_id':c.card_id,'x':0,'y':i*100,'stay_minutes_override':None} for i,c in enumerate(self.cards)]
        self.route=storage.create_route({'plan_id':self.plan.plan_id,'from_card_id':self.cards[0].card_id,'to_card_id':self.cards[1].card_id,'duration_min':10})
        self.edges=[{'edge_id':'e1','from_node_id':'n0','to_node_id':'n1','route_id':self.route.route_id}]

    def tearDown(self):
        storage.engine.dispose();storage.engine=self.old

    async def result(self,nodes=None,edges=None):
        storage.save_canvas(self.plan.plan_id,nodes if nodes is not None else self.nodes,edges if edges is not None else self.edges)
        with patch.object(llm,'chat',new=AsyncMock(return_value='{"建议":[{"severity":"high","text":"已超时"}]}')) as model:
            result=await orchestrator.build_suggestions(self.plan.plan_id)
            model.assert_not_awaited()
        return result

    async def test_extra_reverse_and_duplicate_edges_do_not_cause_false_overload(self):
        long=storage.create_route({'plan_id':self.plan.plan_id,'from_card_id':self.cards[1].card_id,'to_card_id':self.cards[0].card_id,'duration_min':500})
        edges=self.edges+[{'edge_id':'back','from_node_id':'n1','to_node_id':'n0','route_id':long.route_id},{**self.edges[0],'edge_id':'duplicate'}]
        suggestions,facts=await self.result(edges=edges)
        self.assertIn('已知210分钟',facts)
        self.assertTrue(all(s['severity']=='info' for s in suggestions))
        self.assertIn('12:30',suggestions[0]['text'])

    async def test_coordinate_swap_does_not_change_order_or_timing(self):
        baseline=await self.result()
        moved=[{**self.nodes[0],'x':1000,'y':1000},{**self.nodes[1],'x':-1000,'y':-1000}]
        self.assertEqual(await self.result(nodes=moved),baseline)

    async def test_reverse_edge_controls_order_and_duration(self):
        reverse=storage.create_route({'plan_id':self.plan.plan_id,'from_card_id':self.cards[1].card_id,'to_card_id':self.cards[0].card_id,'duration_min':20})
        edges=[{'edge_id':'reverse','from_node_id':'n1','to_node_id':'n0','route_id':reverse.route_id}]
        suggestions,facts=await self.result(edges=edges)
        self.assertIn('已知220分钟',facts)
        self.assertIn('12:40',suggestions[0]['text'])

    async def test_string_override_matches_visible_duration(self):
        nodes=[{**n,'stay_minutes_override':60} for n in self.nodes]
        _,facts=await self.result(nodes=nodes)
        self.assertIn('停留120分钟',facts)
        self.assertIn('已知130分钟',facts)

    async def test_exact_boundary_fits_but_real_overload_warns(self):
        storage.update_plan(self.plan.plan_id,{'day_windows':[{'day':1,'start':'09:00','end':'12:30'}]})
        s,_=await self.result();self.assertEqual(s[0]['severity'],'info')
        storage.update_plan(self.plan.plan_id,{'day_windows':[{'day':1,'start':'09:00','end':'12:29'}]})
        s,_=await self.result();self.assertEqual(s[0]['severity'],'warn');self.assertIn('1 分钟',s[0]['text'])

    async def test_missing_connection_is_unknown_not_falsely_fit_or_over(self):
        s,_=await self.result(edges=[])
        self.assertTrue(any('缺少 1 段' in x['text'] for x in s))
        self.assertFalse(any('可放入时间窗' in x['text'] or '超过时间窗' in x['text'] for x in s))

    async def test_undated_card_matches_frontend_day_one(self):
        for c in self.cards:storage.update_card(c.card_id,{'day':None})
        _,facts=await self.result();self.assertIn('第1天',facts);self.assertNotIn('第0天',facts)

    async def test_undo_readdition_restores_previous_learning(self):
        pid=self.plan.plan_id;node=self.nodes[0]
        for nodes,source in [([node],'canvas'),([],'canvas'),([node],'canvas'),([],'undo')]:
            storage.save_canvas(pid,nodes,[],event_source=source)
        self.assertEqual(preferences.profile(pid)['dimensions']['art']['weight'],.01)
        storage.save_canvas(pid,[node],[],event_source='redo')
        self.assertEqual(preferences.profile(pid)['dimensions']['art']['weight'],.01)

if __name__=='__main__':unittest.main()
