"""Inspiration model HTTP adapter. Never falls back to generated or demo facts."""
import asyncio
import json
import logging
import os
import re
import httpx
from pydantic import ValidationError
from .inspiration_schemas import Extraction, Problem
from .inspiration_cluster import unit
from . import storage
from .inspiration_storage import Vector, digest

logger = logging.getLogger(__name__)
EXTRACTION_EXAMPLE = """示例仅演示 JSON 格式，不能将示例地点、引文或 ID 写进实际结果。
示例输入：block_id 为 example，原文为「在示例公园散步。」
示例输出：
{"mentions":[{"local_id":"m1","name":"示例公园","polarity":"neutral","evidence":[{"block_id":"example","quote":"示例公园散步"}]}],"fragments":[{"mention_local_ids":["m1"],"activity":["散步"],"environment":["公园"],"atmosphere":[],"pace":"unknown","time_hint":"any","polarity":"neutral","evidence":[{"block_id":"example","quote":"示例公园散步"}]}]}
没有可提取内容时返回 {"mentions":[],"fragments":[]}。"""


def _parse_extraction_response(data, schema):
    choice = data['choices'][0]
    if choice.get('finish_reason') == 'length':
        raise ValueError('truncated')
    content = choice['message']['content']
    if content is None or isinstance(content, str) and not content.strip():
        raise ValueError('empty_content')
    if not isinstance(content, str):
        raise ValueError('unexpected_content_type')
    fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', content.strip(), flags=re.I | re.S)
    return schema.model_validate(json.loads(fenced[1] if fenced else content))

class Qwen:
    def __init__(self): self.limit=asyncio.Semaphore(2)

    def config(self, role=None):
        if role and (base := os.getenv(f'INSPIRATION_{role}_BASE_URL','').strip()):
            key=os.getenv(f'INSPIRATION_{role}_API_KEY','').strip()
            if not key: raise Problem('MODEL_CONFIG_MISSING',f'请配置 INSPIRATION_{role}_API_KEY',503)
            return base.rstrip('/'),key
        base=os.getenv('INSPIRATION_QWEN_BASE_URL','').rstrip('/')
        workspace=os.getenv('INSPIRATION_QWEN_WORKSPACE_ID','')
        if not base and workspace: base=f'https://{workspace}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1'
        key=os.getenv('DASHSCOPE_API_KEY','')
        if not base or not key: raise Problem('MODEL_CONFIG_MISSING','请配置千问业务空间地址与 DASHSCOPE_API_KEY',503)
        return base,key

    async def request(self,path,body,role=None):
        base,key=self.config(role)
        async with self.limit:
            async with httpx.AsyncClient(timeout=httpx.Timeout(90,connect=10,write=30,pool=10)) as client:
                for attempt in range(3):
                    try:
                        r=await client.post(base+path,headers={'Authorization':'Bearer '+key},json=body)
                        if r.status_code in (401,403,404): raise Problem('MODEL_UNAVAILABLE','模型或凭据不可用，请检查控制台权限',503)
                        if r.status_code==429 or r.status_code>=500:
                            if attempt==2: break
                            delay=[1,3][attempt]
                            try: delay=min(float(r.headers.get('Retry-After',delay)),30)
                            except ValueError: pass
                            await asyncio.sleep(max(0,delay)); continue
                        if r.status_code>=400: raise Problem('MODEL_REQUEST_REJECTED','模型拒绝请求，请检查模型与接口配置',503)
                        return r.json()
                    except (httpx.TransportError,ValueError):
                        if attempt==2: break
                        await asyncio.sleep([1,3][attempt])
        raise Problem('MODEL_TEMPORARY_FAILURE','模型暂时不可用，请重试失败素材',503)

    async def extract(self,prompt,schema,images=()):
        schema_prompt = 'JSON schema:\n' + json.dumps(schema.model_json_schema(), ensure_ascii=False)
        if schema is Extraction:
            schema_prompt += '\n' + EXTRACTION_EXAMPLE
        content=[{'type':'text','text':schema_prompt+'\n\n'+prompt}]
        for image in images: content.append({'type':'image_url','image_url':{'url':image}})
        if images:
            custom_vision=bool(os.getenv('INSPIRATION_VISION_BASE_URL','').strip())
            role='VISION' if custom_vision else None
            model=(os.getenv('INSPIRATION_VISION_MODEL','').strip() or 'deepseek-flash') if custom_vision else 'qwen3-vl-plus'
        else:
            role='TEXT'
            model=os.getenv('INSPIRATION_TEXT_MODEL','').strip() or 'qwen3-vl-plus'
        custom_endpoint=role and os.getenv(f'INSPIRATION_{role}_BASE_URL','').strip()
        failures = []
        for attempt in range(2):
            message=content[0]['text'] if custom_endpoint and not images else content
            body={'model':model,'temperature':0,'stream':False,'max_tokens':8192,'response_format':{'type':'json_object'},'messages':[{'role':'user','content':message}]}
            if model.lower().startswith('deepseek-'):
                body['thinking'] = {'type': 'disabled'}
            elif images or not custom_endpoint:
                body['enable_thinking'] = False
            data=await self.request('/chat/completions',body,role)
            try:
                return _parse_extraction_response(data, schema)
            except ValidationError as error:
                types = sorted({entry['type'] for entry in error.errors(include_input=False)})
                failures.append('schema:' + ','.join(types))
            except json.JSONDecodeError:
                failures.append('invalid_json')
            except ValueError as error:
                failures.append(str(error))
            except (KeyError, IndexError, TypeError, AttributeError):
                failures.append('unexpected_response')
            if attempt == 0:
                content[0]['text'] = ('上次未返回符合要求的 JSON。每个对象保留必填字段和原文短引文，'
                                      '省略重复项，只输出一个完整的 JSON 对象。\n\n' + content[0]['text'])
        logger.warning('Inspiration extraction failed: model=%s schema=%s response=%s',
                       model, schema.__name__, ' / '.join(failures))
        raise Problem('EXTRACTION_INVALID','模型输出无法验证，请拆分或重试素材',503)

    async def embed(self,texts):
        model=os.getenv('INSPIRATION_EMBEDDING_MODEL','').strip() or 'text-embedding-v4'
        namespace=os.getenv('INSPIRATION_EMBEDDING_BASE_URL','').strip().rstrip('/')
        results={}; missing=[]
        with storage._session() as s:
            for t in dict.fromkeys(texts):
                key=digest([namespace,model,1024,t])
                row=s.get(Vector,key)
                if row:
                    try: results[t]=unit(row.vector,1024).tolist(); continue
                    except ValueError: pass
                missing.append((t,key))
        for start in range(0,len(missing),10):
            batch=missing[start:start+10]
            body={'model':model,'input':[t for t,k in batch]}
            if model=='text-embedding-v4': body.update(dimensions=1024,encoding_format='float')
            data=await self.request('/embeddings',body,'EMBEDDING')
            try:
                indexed={v['index']:unit(v['embedding'],1024).tolist() for v in data['data']}
                if set(indexed)!=set(range(len(batch))): raise ValueError()
            except (KeyError,ValueError,TypeError): raise Problem('EMBEDDING_INVALID','语义向量格式错误',503)
            with storage._session() as s:
                for i,(t,k) in enumerate(batch):
                    results[t]=indexed[i]; s.merge(Vector(cache_key=k,vector=indexed[i]))
                s.commit()
        return results

qwen=Qwen()
