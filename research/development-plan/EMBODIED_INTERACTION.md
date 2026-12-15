# RENAT AI — Embodied Interaction 연구 책임
2026-12-15 공동 계획 정본: [RENAT Embodied Co-Creation](https://github.com/ronarkim-max/Renat-table-v2/blob/main/docs/EMBODIED_CO_CREATION.md). Table 문서가 공통 목표/단계/성공 기준의 단일 정본이다. 이 문서는 AI 고유 연구를 보완하며 [CREATIVE_INTELLIGENCE_REDESIGN](CREATIVE_INTELLIGENCE_REDESIGN.md), AGENTS, ICP/Intelligence Continuity/Progressive Model Independence/Frontier Continuity/VEP와 진행 중 평가·실험·승인 경계를 유지한다.

## 1. 지능 목표
Skydive 수준의 실시간 협업을 넘어서 인간과 공통 창작 세계에서 언어·신체·감각·구조·인과·개념을 직접 연결하고, 새로운 실험·법칙·도구·UI를 발명하는 지능. 별도 거대 voice agent나 외부 API 래퍼를 장기 정본으로 만들지 않는다. 감각/의도 판단/실행/발명과 연속 상호작용을 최종적으로 독자 신경망 및 공통 내부 표현에 내재화. 초기에는 검증된 경량 기술/기존 모델을 사용해 빠른 실제 경로를 만든다. Table 직접 편집은 AI의 부재 시에도 동작.

## 2. 흡수 후보 (코드/가중치별 권리·리비전·실측 사전 확인)
- [Thinking Machines Interaction Models](https://thinkingmachines.ai/blog/interaction-models/): 지속 입력/출력과 비동기 추론, 맥락 공유. 공개 원리/공개 구현만 흡수; 가중치 공개 전제 금지.
- [Moshi](https://github.com/kyutai-labs/moshi) / Mimi, [PersonaPlex](https://github.com/NVIDIA/personaplex): 양방향 음성, 턴 처리, streaming audio token. 대형 모델을 현 6GB에서 상시 구동 가능하다고 가정하지 말고 구조/레시피/경량 구현을 조사.
- [MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o) 및 [MiniCPM-o-Demo](https://github.com/OpenBMB/MiniCPM-o-Demo): 음성+영상 동시 입출력 구현. 한국어 음성 품질/실제 요구 VRAM 확인. [Haru](https://github.com/higurashi-ai/haru), [Sophon-Realtime](https://github.com/adventists-ai/sophon-realtime) 등 최신 소형/양자화 공개 후보는 독립 실측·권리 확인, 공급자 벤치마크 그대로 신뢰 금지.
- [jax-realtime](https://github.com/sachinkesiraju/jax-realtime): 독립 개발자의 브라우저 내 소형 cascade, micro-turn, echo-aware barge-in, CPU VAD. 프로젝트 주장 재현 필요. 전체 의존성을 가져오기보다 기존 런타임에 적합한 실제 구현/정책을 재사용.
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), Whisper/whisper.cpp, Silero VAD, [MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano), 기존 시스템 TTS: 한국어 및 창작 전문어 품질, streaming 여부, CPU/RAM/RTF, 음질/지연/중단/라이선스 비교. 한국어 지원은 모델 단위 확인. [Pipecat](https://github.com/pipecat-ai/pipecat)와 [LiveKit Agents](https://github.com/livekit/agents): endpointing, barge-in, cancel, streaming, echo 처리 및 turn lifecycle 구현 우선 조사. 전체 프레임워크 설치를 기본으로 하지 않는다.
- Table의 XR Blocks/Human I/O/Sensible Agent/AgentHands/CommSketch/Spatial++ 연구 지도 함께 활용. 인식/언어/센서/대상 참조를 별개의 독립 명령으로 처리하는 방식과 실제 융합을 비교한다.

## 3. 실험 순서
A0 기존 AI 런타임/Act/관측/이벤트 연결 및 현재 모델 지연 baseline. 기존 SENS/REC/FUSION/SYN/HYB 결과와 진행 중 작업 보존. 한국어 음성·손짓·참조·정정 fixture는 로컬/허용된 합성 또는 사용자가 명시적으로 기록한 자료. 모델 의존성/캐시 Table과 중복 방지.
A1 CPU 중심 streaming ASR→기존 의도 판단/typed action→TTS + 즉시 취소. 초기 cascade는 실용성/대조군으로서 허용, 궁극적 native full duplex와 구분. 입력/출력 중단뿐 아니라 실행 경합, 이미 적용된 수정, 보호 pin 및 오래된 revision 처리. 한국어/영어 기술 혼용, 작업 중 재생음/에코/침묵/정정, latency/CPU/RAM/VRAM/오디오 xrun 측정.
A2 timestamp 기반 gesture trajectory/target candidates/partial transcript/context revision과 기존 감각·구조 표현 결속. 음성만/제스처만/late fusion/공유 표현을 같은 과제로 비교. 입력 교란, 참조 대상을 바꾼 counterfactual, 다른 작품, 가려짐/누락, 거짓 입력 및 유효하지 않은 좌표를 검증. 마이크로턴은 필요한 경우에만 지능 호출하며 상시 전체 video token 처리 금지.
A3 fast continuous control과 느린 발명/연구 추론을 공유 맥락에 연결. 사용자가 대화 중에 의미를 정정하면 진행 중 후보를 갱신·폐기; 결과의 revision 및 근거 확인. 빠른 경로의 false activation/cost/quality를 독립 측정. 실시간성이 낮은 연구를 UI가 멈추게 하지 않음.
A4 시범으로 새로운 입력→법칙·도구 매핑, 감각 피드백, 여러 가설/실험, 전문 창작 결과를 실제 Table에서 실행. LCE 격리와 인간 직접 편집/재사용. AI의 유용한 의도/감각/발명 지식을 독자 모델로 학습하는 경로를 사전등록하고 지능 보존, 실제 창작 일반화 및 자원 Pareto 확인. 특정 명령 세트 과적합이나 도구 호출 성공률만으로 지능 개선 주장 금지.
A5 native latent/streaming audio-visual-interaction 모델 연구: 경량 학습, multimodal alignment/latent communication, 중단/턴·공간 근거·시간 연속성, 능력 압축/지식 이전. 기존 FUSION/REC 실패를 반영하여 대조군/정보 보존 검증. 가변 계산은 실제 연산 절감 검증; soft mixture를 계산 경량화라 부르지 않는다. 결과에 따라 구조 선택; 외부 대형 모델 추가를 기본 해결책으로 하지 않는다.
공통 기준은 정본 E0~E5 및 지연·인간 평가·안전 기준. 기존 승인 없이 새 다운로드/설치/비용/사용자 데이터 외부 전송/학습/코드 병합 금지. GPU-HOLD 동작 및 VRAM 해제/공유 작업 충돌 확인. 새 프로젝트 관리 계층 금지.
