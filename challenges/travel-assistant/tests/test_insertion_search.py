import unittest
from unittest.mock import patch
import httpx
from server import searcher

class InsertionSearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_shopping_filters_out_park_and_uses_requested_city(self):
        original=httpx.AsyncClient
        def handler(request):
            self.assertEqual(request.url.params['city'],'上海')
            self.assertEqual(request.url.params['types'],'060100|060400')
            return httpx.Response(200,json={'status':'1','pois':[
                {'id':'park','name':'公园','typecode':'110101','location':'121.4,31.2'},
                {'id':'mall','name':'商场','typecode':'060101','location':'121.4,31.2'}]})
        with patch.object(searcher,'MOCK_MODE',False),patch.object(searcher,'AMAP_KEY','test'),patch.object(searcher.httpx,'AsyncClient',lambda **kw:original(transport=httpx.MockTransport(handler),**kw)):
            result=await searcher.insertion_pois('上海','attraction','shopping')
        self.assertEqual([p['title'] for p in result],['商场'])
        self.assertEqual(result[0]['data_source'],'amap')

    async def test_missing_live_credentials_never_returns_demo(self):
        with patch.object(searcher,'MOCK_MODE',False),patch.object(searcher,'AMAP_KEY',''):
            self.assertEqual(await searcher.insertion_pois('杭州','attraction','shopping'),[])
