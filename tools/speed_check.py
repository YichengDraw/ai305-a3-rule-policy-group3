"""Time a local headless WebSocket client including rendering. Run from the repository root."""
import asyncio
import os
import sys
import time
from aiohttp import ClientSession, web

async def benchmark(mode, speed, preset):
    os.environ['A3_START_EXAMPLE'] = preset
    from demo.server import DemoServer, SPEED_PERIOD_S
    if mode not in SPEED_PERIOD_S or speed not in (1, 2, 3):
        raise ValueError("Choose eco, smooth, realtime or max and arm speed 1, 2 or 3")
    server = DemoServer(host='127.0.0.1', port=0)
    runner = web.AppRunner(server.create_app())
    await runner.setup()
    try:
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        async with ClientSession() as client:
            async with client.ws_connect(f'http://127.0.0.1:{runner.addresses[0][1]}/ws',max_msg_size=16000000) as ws:
                async def receive():
                    m = await asyncio.wait_for(ws.receive_json(), 90)
                    if m.get('type')=='error':
                        raise RuntimeError(m)
                    return m
                while (await receive()).get('status')!='design':
                    pass
                await ws.send_json(dict(type='set_speed',speed=mode))
                await ws.send_json(dict(type='set_options',hw_speed=speed))
                while True:
                    m = await receive()
                    if m.get('speed_mode')==mode and m.get('hw_speed')==speed:
                        break
                print(preset,mode,speed,'ready',flush=True)
                t = time.perf_counter()
                await ws.send_json(dict(type='start'))
                last = frames = 0
                while True:
                    m = await receive()
                    if m.get('step',0)>last:
                        frames+=1
                        last=m['step']
                    if m.get('status') in ('success','failed') or (frames and frames%50==0):
                        print(m.get('status'),last,frames,m.get('target_counts'),m.get('outside'),m.get('stable_steps'),round(time.perf_counter()-t,2),flush=True)
                    if m.get('status') in ('success','failed'):
                        return
    finally:
        await runner.cleanup()

if __name__ == '__main__':
    asyncio.run(benchmark(sys.argv[1],float(sys.argv[2]),sys.argv[3]))
