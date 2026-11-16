"""Real image HTTP routes plus actual asset helpers and existing auth body.

The gateway lease/active session is a CPU fixture. No models, GPU or rendered
avatar are exercised by this suite; readiness still needs full deployment tests.
"""
import ast
import asyncio
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import httpx
from fastapi import FastAPI, HTTPException
from PIL import Image
from starlette.datastructures import QueryParams

H = Path(__file__).resolve().parents[1]
ENGINE = H/'app/engine'
PACKAGE = 'image_feature_test'
package = types.ModuleType(PACKAGE); package.__path__ = []
sys.modules[PACKAGE] = package
assets = types.ModuleType(PACKAGE+'.platform_assets')
wanted = {'root','asset_path','authorize','idle','read_upload','immutable_write'}
tree = ast.parse((ENGINE/'platform_assets.py').read_bytes())
nodes = [n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in wanted]
assert len(nodes) == len(wanted)
assets.__dict__.update(os=os,Path=Path,re=re,HTTPException=HTTPException,MAX_UPLOAD=10*1024*1024)
exec(compile(ast.Module(body=nodes,type_ignores=[]),'actual_platform_asset_helpers.py','exec'),assets.__dict__)
sys.modules[assets.__name__] = assets; package.platform_assets = assets
gateway = types.ModuleType(PACKAGE+'.app')
auth = next(n for n in ast.parse((ENGINE/'app.py').read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='authorized')
gateway.__dict__.update(os=os,secrets=secrets)
exec(compile(ast.Module(body=[auth],type_ignores=[]),'actual_gateway_authorization.py','exec'),gateway.__dict__)
sys.modules[gateway.__name__] = gateway; package.app = gateway
spec = importlib.util.spec_from_file_location(PACKAGE+'.public_images',ENGINE/'public_images.py')
images = importlib.util.module_from_spec(spec);sys.modules[spec.name]=images;spec.loader.exec_module(images)


def png(color='red', size=(12,18)):
    target=io.BytesIO();Image.new('RGB',size,color).save(target,format='PNG');return target.getvalue()


class ImageRoutes(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.private=self.root/'assets';self.private.mkdir();self.public=self.root/'public';self.public.mkdir()
        gateway.POSTER=self.root/'default.png';gateway.POSTER.write_bytes(png())
        gateway._lease=asyncio.Lock();gateway._active_sid=None
        self.env=patch.dict(os.environ,DH_PLATFORM_ASSETS=str(self.private),DH_PUBLIC_IMAGES_DIR=str(self.public),DH_INTERNAL_API_KEY='cpu-test-key')
        self.env.start();app=FastAPI();app.include_router(images.router)
        self.client=httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://fixture')

    async def asyncTearDown(self):
        await self.client.aclose();self.env.stop();self.temp.cleanup()

    async def upload(self, raw=None, key='cpu-test-key', **kwargs):
        return await self.client.post('/api/images',files={'image':('portrait.png',png('blue') if raw is None else raw,'image/png')},
            data={'name':kwargs.get('name','测试形象')},headers={'Authorization':'Bearer '+key})

    async def test_default_catalog_and_preview_are_exact_original_bytes(self):
        response=await self.client.get('/api/images');self.assertEqual(response.status_code,200)
        data=response.json();self.assertEqual(data['default_image_id'],'img_native_default')
        preview=await self.client.get(data['images'][0]['preview_url'])
        self.assertEqual(preview.content,gateway.POSTER.read_bytes());self.assertEqual(preview.headers['cache-control'],'no-store')

    async def test_unauthenticated_upload_cannot_write_assets(self):
        result=await self.upload(key='');self.assertEqual(result.status_code,401)
        self.assertEqual(list(self.private.iterdir()),[]);self.assertEqual(list(self.public.iterdir()),[])

    async def test_wrong_key_cannot_write_assets(self):
        self.assertEqual((await self.upload(key='wrong')).status_code,401)
        self.assertEqual(list(self.private.iterdir()),[])

    async def test_authorized_upload_is_selectable_without_model_preparation(self):
        response=await self.upload();self.assertEqual(response.status_code,200)
        value=response.json();self.assertFalse(value['ready_for_conversation']);self.assertEqual(value['status'],'stored')
        row=value['image'];choice=images.select_query(QueryParams(image_id=row['id'],image_revision=row['revision']))
        self.assertEqual(choice['image_id'],row['id']);self.assertIsNone(gateway._active_sid)
        preview=await self.client.get(row['preview_url']);self.assertEqual(preview.status_code,200)
        self.assertEqual(Image.open(io.BytesIO(preview.content)).getpixel((0,0)),(0,0,255))

    async def test_existing_private_image_is_not_exposed_or_selectable(self):
        (self.private/'img_secret.png').write_bytes(png('green'))
        menu=(await self.client.get('/api/images')).text;self.assertNotIn('img_secret',menu)
        self.assertEqual((await self.client.get('/api/images/img_secret/selection')).status_code,404)

    async def test_nondefault_revision_is_required_and_pinned(self):
        row=(await self.upload()).json()['image']
        self.assertEqual((await self.client.get('/api/images/'+row['id']+'/selection')).status_code,409)
        self.assertEqual((await self.client.get('/api/images/'+row['id']+'/selection?revision=stale')).status_code,409)

    async def test_duplicate_query_rejected(self):
        with self.assertRaises(HTTPException) as caught:images.select_query(QueryParams('image_id=img_native_default&image_id=img_private'))
        self.assertEqual(caught.exception.status_code,400)

    async def test_busy_upload_leaves_images_unchanged(self):
        gateway._active_sid='cpu-fixture-session'
        result=await self.upload();self.assertEqual(result.status_code,409)
        self.assertEqual(list(self.private.iterdir()),[])

    async def test_upload_waits_for_lease_and_rechecks_busy(self):
        await gateway._lease.acquire();task=asyncio.create_task(self.upload())
        await asyncio.sleep(.01);self.assertFalse(task.done())
        gateway._active_sid='other-session';gateway._lease.release()
        self.assertEqual((await task).status_code,409);self.assertEqual(list(self.private.iterdir()),[])

    async def test_same_upload_has_one_catalog_entry_and_stable_revision(self):
        first=(await self.upload()).json()['image'];second=(await self.upload()).json()['image']
        self.assertEqual(first,second);self.assertEqual(len(images.catalog()['images']),2)

    async def test_changed_pinned_asset_fails_closed(self):
        row=(await self.upload()).json()['image'];(self.private/(row['id']+'.png')).write_bytes(png('green'))
        self.assertEqual((await self.client.get('/api/images')).status_code,503)
        self.assertEqual((await self.client.get(row['preview_url'])).status_code,503)

    async def test_invalid_images_rejected_without_writes(self):
        for raw in (b'',b'not an image',png()[:25]):
            with self.subTest(size=len(raw)):self.assertEqual((await self.upload(raw)).status_code,400)
        self.assertEqual(list(self.private.iterdir()),[])

    async def test_oversized_upload_rejected(self):
        self.assertEqual((await self.upload(b'x'*(10*1024*1024+1))).status_code,400)

    async def test_too_many_pixels_rejected(self):
        self.assertEqual((await self.upload(png(size=(4001,4000)))).status_code,400)

    async def test_broken_catalog_preserved_on_upload(self):
        original=b'{"schema":1,"schema":2,"images":[]}'
        path=self.public/'catalog.json';path.write_bytes(original)
        self.assertEqual((await self.upload()).status_code,503)
        self.assertEqual(path.read_bytes(),original);self.assertEqual(list(self.private.iterdir()),[])

    async def test_traversal_query_rejected(self):
        with self.assertRaises(HTTPException) as caught:images.select('../img_hidden')
        self.assertEqual(caught.exception.status_code,400)

    async def test_different_choices_remain_independent(self):
        blue=(await self.upload(png('blue'))).json()['image'];green=(await self.upload(png('green'))).json()['image']
        for row,color in ((blue,(0,0,255)),(green,(0,128,0)),(blue,(0,0,255))):
            result=await self.client.get(row['preview_url']);self.assertEqual(result.status_code,200)
            self.assertEqual(Image.open(io.BytesIO(result.content)).getpixel((0,0)),color)


if __name__=='__main__':unittest.main(verbosity=2)
