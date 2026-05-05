import odrive
import asyncio
async def main():
    a,b = await odrive.find_async()
    print(a,b)

asyncio.run(main())