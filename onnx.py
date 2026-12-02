import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware     # ← CORS
from PIL import Image, ImageOps
import io
import os
import numpy as np

app = FastAPI()
app.add_middleware(                                    # ← CORS
  CORSMiddleware,
  allow_origins=["*"],
  allow_methods=["*"],
  allow_headers=["*"],
)

if __name__ == "__main__":
  uvicorn.run( 'onnx:app', host="127.0.0.1", port=8000, reload=True )

session = ort.InferenceSession( os.path.join( os.path.dirname(__file__), "best.onnx" ) )
model_name = session.get_inputs()[0].name
names = { 0: '빈자리', 1: '주차됨' }

@app.post("/onnx")
async def onnx( file: UploadFile ) :
  image_bytes = await file.read()
  img = Image.open( io.BytesIO( image_bytes ) ).convert('RGB')
  img = ImageOps.pad( img, (640, 640), color=(114, 114, 114) )
  img = np.array( img, dtype=np.float32 ) / 255.0
  img = np.transpose( img, ( 2, 0, 1 ) )
  tensor = np.expand_dims( img, axis=0 )
  preds = session.run( None, { model_name: tensor } )[0][0]
  detections = []
  empty_count = 0
  parked_count = 0
  for row in preds:
    score = float( row[4] )
    class_id = int( row[5] )                            # 0: 빈자리, 1: 주차됨
    if score >= 0.5 :
      x1 = int( row[0] )
      y1 = int( row[1] )
      x2 = int( row[2] )
      y2 = int( row[3] )
      if class_id == 0 :
        empty_count += 1
      else :
        parked_count += 1
      detections.append( {
        '상태' : names[class_id],
        '신뢰도' : round( score, 4 ),
        '좌표' : [ x1, y1, x2, y2 ]
      } )
  return {
    '탐지개수' : len( detections ),
    '빈자리수' : empty_count,
    '주차수' : parked_count,
    '탐지목록' : detections
  }