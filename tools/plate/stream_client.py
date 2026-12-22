# ~~ 스트리밍 차량별 번호판 결과를 터미널에 출력하며, 이동한 CLI·기본 영상 경로를 연결합니다.
"""영상의 차량별 번호판 결과를 도착하는 순서대로 터미널에 표시한다."""

import argparse
import json
import mimetypes
import sys
from pathlib import Path

import requests

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Service.plate_paths import ENTRY_VIDEO  # noqa: E402
from Service.server_config import PLATE_BASE_URL  # noqa: E402

STREAM_URL = f'{PLATE_BASE_URL}/video/stream'
MEDIA_TYPE = 'application/x-ndjson'


def positive_step(value):
    step = int(value)
    if step < 1:
        raise argparse.ArgumentTypeError('프레임 간격은 1 이상이어야 해요.')
    return step


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description='영상의 차량별 번호판 결과를 실시간으로 표시합니다.')
    parser.add_argument('path', nargs='?', type=Path, default=ENTRY_VIDEO, help='영상 경로 (기본값은 입구 샘플 영상)')
    parser.add_argument('--step', type=positive_step, default=1, help='분석할 프레임 간격 (기본값은 1)')
    args = parser.parse_args(argv)
    args.path = args.path.expanduser().resolve()
    if not args.path.is_file():
        parser.error(f'영상 파일이 없어요. {args.path}')
    return args


def print_vehicle_events(response):
    if response.status_code != 200:
        try:
            detail = response.json().get('detail', '')
        except (AttributeError, ValueError):
            detail = ''
        raise SystemExit(f'영상 스트림 요청에 실패했어요 (HTTP {response.status_code}). {detail}'.strip())

    content_type = response.headers.get('Content-Type', '').split(';', 1)[0].strip().lower()
    if content_type != MEDIA_TYPE:
        raise SystemExit('서버에서 번호판 스트리밍 응답을 받지 못했어요.')

    found = False
    # 기본 읽기 크기로는 짧은 차량 이벤트가 버퍼에 남을 수 있어 줄바꿈이 도착하는 즉시 처리한다.
    for line in response.iter_lines(chunk_size=1, delimiter=b'\n'):
        if not line:
            continue
        try:
            event = json.loads(line.decode('utf-8'))
            kind = event['종류']
            if kind == '오류':
                raise SystemExit(event.get('메시지') or '영상 분석 중 오류가 났어요.')
            if kind != '차량':
                raise ValueError('지원하지 않는 이벤트')
            print(
                f"{event['순서']}번 차량 | 번호판 {event['번호판'] or '미확정'} | 상태 {event['상태']} "
                f"| 영상 {event['처음초']}~{event['마지막초']}초 | {event['표수']}표",
                flush=True,
            )
            found = True
        except (KeyError, TypeError, ValueError):
            raise SystemExit('서버에서 번호판 결과를 읽을 수 없어요.') from None

    if not found:
        print('감지된 차량이 없어요.', flush=True)


def stream_video(path, step=1):
    mime_type = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
    try:
        video = path.open('rb')
    except OSError as error:
        raise SystemExit(f'영상 파일을 열 수 없어요. {error}') from None

    try:
        # 차량이 나타나기까지 걸리는 시간은 영상마다 달라 연결 시간만 제한한다.
        with video, requests.post(
            STREAM_URL,
            params={'step': step},
            files={'file': (path.name, video, mime_type)},
            headers={'Accept': MEDIA_TYPE},
            timeout=(5, None),
            stream=True,
        ) as response:
            print_vehicle_events(response)
    except requests.RequestException as error:
        raise SystemExit(f'{STREAM_URL}에서 번호판 결과를 받지 못했어요. {error}') from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == '__main__':
    arguments = parse_arguments()
    stream_video(arguments.path, arguments.step)
