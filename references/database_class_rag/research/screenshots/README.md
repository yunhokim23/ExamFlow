# 2026-11-11 RAGAS 평가 원본 스크린샷

아래 4개 PNG 파일은 사용자가 채팅에 직접 첨부한 이미지를 **크기·해상도·압축 방식 변경 없이 원본 바이트 그대로** 보관한 것이다. 표 수치를 다시 입력한 차트가 아니라 실제 평가 UI 화면이다.

| 평가 | 스크린샷 | 원본 크기(byte) | SHA-256 (원본 PNG) |
|---|---|---:|---|
| #14 | [evaluation-14-original.png](evaluation-14-original.png) | 155145 | `a5fdb245ba6d256c8219428a47033cae139ecd8c12a953662d3d467594ec84d6` |
| #15 | [evaluation-15-original.png](evaluation-15-original.png) | 150442 | `d624b2c115dc62a512536530d3464b2084fbb00e59bc33acc610aa886e76fea1` |
| #16 | [evaluation-16-original.png](evaluation-16-original.png) | 154772 | `d50221abadc4699feb176e4d898852dd035ca097d71d98ece286d23823c03fac` |
| #17 | [evaluation-17-original.png](evaluation-17-original.png) | 153840 | `1afb9155cd9fb31918687ee5386ae63842531f30329e7204a5ce0d1c1019c6a0` |

이미지가 증명하는 것: 화면에 표시된 k, mode 텍스트, 질문별 점수·발췌 수, 전체 RAGAS 지표, 시간.

이미지가 **증명하지 않는 것**: 교수 서버가 실제 실행한 `agent.py` 코드 전문/버전, 문서의 정확한 바이너리 해시, 리랭커 내부 후보 수, 새로운 논문에서의 범용 성능.

**#5~#8, #19~#20** 점수는 과거 대화로 회수했지만 원본 이미지가 현재 확보된 첨부에 없어 정확도 이미지를 임의로 만들어 넣지 않았다.
