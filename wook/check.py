# check.py

from random import randint

import uvicorn
from fastapi import FastAPI

app = FastAPI()


@app.get("/check")
def check() -> int:
    print("숫자생성~")
    return randint(1, 9)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)