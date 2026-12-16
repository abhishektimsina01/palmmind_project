import asyncio
import httpx
import time

async def main():
    async with httpx.AsyncClient() as client:

        start = time.time()

        task1 = asyncio.create_task(
            client.get("http://127.0.0.1:8000/wait")
        )

        await asyncio.sleep(1)

        task2 = asyncio.create_task(
            client.get("http://127.0.0.1:8000/wait")
        )

        await asyncio.gather(task1, task2)

        print("Total time:", time.time() - start)

asyncio.run(main())