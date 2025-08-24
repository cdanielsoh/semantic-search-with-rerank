# 🔍 다국어 의미 검색 데모

Amazon Bedrock을 활용한 한국어-영어 다국어 의미 검색 시스템입니다. 다양한 임베딩 모델과 검색 방법을 비교하고 테스트할 수 있습니다.

## ✨ 주요 기능

### 🤖 임베딩 모델
- **Amazon Titan Text v2**: 텍스트 임베딩 (1024차원)
- **Cohere Multilingual v3**: 다국어 특화 의미 검색 모델 (1024차원)

### 🔍 검색 방법
1. **기본 Semantic Search**: 순수 임베딩 유사도 기반
2. **향상된 하이브리드 검색**: Semantic + Keyword Search
3. **Reranker 비교**: Cohere Rerank v3.5 적용 전후 비교

### 📊 유사도 메트릭
- **코사인 유사도**: 벡터 간 각도 측정 (고차원 데이터에 적합)
- **유클리드 거리**: 직선 거리 측정

### 🎯 Cohere 리랭커
- 모든 검색 방법에서 선택적으로 활성화 가능
- 검색 결과의 관련성을 재평가하여 순위 조정

## 🛠️ 설치 및 실행

### 사전 요구사항
```bash
# Python 3.8+ 필요
pip install -r requirements.txt
```

### AWS 설정
```bash
# AWS CLI 설정 또는 IAM 역할 사용
# 다음 권한 필요:
# - bedrock:InvokeModel
# - bedrock-agent-runtime:Rerank
```

### 실행
```bash
streamlit run streamlit_app.py
```

브라우저에서 `http://localhost:8501`로 접속하세요.

## 📦 데모 데이터

### 제품 속성 (각 5개)
- **색상**: 흰색/white, 검은색/black, 빨간색/red
- **소재**: 면/cotton, 실크/silk, 울/wool, 데님/denim, 가죽/leather  
- **브랜드**: 프리미엄, 캐주얼, 스포츠, 빈티지, 모던
- **상품 타입**: 셔츠/shirt, 바지/pants, 드레스/dress, 자켓/jacket, 신발/shoes

### 다국어 지원
각 속성은 한국어와 영어 용어를 모두 포함합니다:
- 한국어 네이티브: "검은색", "신발"
- 한국어 외래어: "블랙", "스니커즈" 
- 영어: "black", "shoes"

총 25개의 다양한 제품이 자동 생성됩니다.

## 🎮 사용 방법

### 1. 기본 설정
- **임베딩 모델 선택**: Amazon Titan v2 또는 Cohere Multilingual v3
- **검색 방법 선택**: 기본/하이브리드/비교 모드
- **리랭커 활성화**: 🎯 체크박스로 on/off
- **결과 수 조정**: 1-10개 설정

### 2. 검색 테스트
다음과 같은 검색어를 시도해보세요:

#### 색상 검색
```
흰색          # 한국어 네이티브
White         # 영어
화이트        # 한국어 외래어
navy blue     # 영어 구문
```

#### 소재 검색
```
면            # 한국어 (cotton)
silk          # 영어
데님          # 한국어 외래어 (denim)
가죽          # 한국어 (leather)
```

#### 복합 검색
```
white shirt   # 영어 조합
흰색 신발     # 한국어 조합  
silk dress    # 영어 소재+타입
레더 자켓     # 한국어 혼합
```

### 3. 결과 분석
각 검색 결과에서 확인할 수 있는 정보:
- **유사도 점수**: 검색어와의 관련성
- **제품 속성**: 색상, 소재, 브랜드, 타입
- **매칭 설명**: 속성 일치도 (하이브리드 검색 시)
- **리랭커 점수**: Cohere 리랭킹 적용 시

## 🔬 검색 방법 비교

### 기본 의미 검색
- 순수 임베딩 벡터 유사도만 사용
- 의미적 관련성에만 의존
- 빠른 검색 속도

### 향상된 하이브리드 검색  
- 의미 유사도 (60%) + 속성 매칭 (40%) 결합
- 키워드와 의미를 모두 고려
- 더 정확한 결과 제공

### 리랭커 비교 모드
- 같은 검색을 리랭커 적용 전후로 비교
- 결과 순위 변화를 시각적으로 확인
- 리랭커 효과 분석 제공

## 📁 파일 구조

```
semantic-text-search/
├── streamlit_app.py      # 메인 Streamlit 애플리케이션
├── embeddings.py         # 임베딩 생성 함수 (Titan, Cohere)
├── vector_db.py          # ChromaDB 래퍼 클래스
├── search_tuning.py      # 하이브리드 검색 및 리랭커
├── demo.py              # 제품 카탈로그 생성
├── requirements.txt      # Python 의존성
└── README.md            # 이 파일
```

## 🔧 커스터마이징

### 데이터 확장
`demo.py`의 속성 정의를 수정하여 새로운 제품 카테고리 추가:
```python
COLORS = {
    "purple": {"en": ["purple", "violet"], "ko": ["보라색", "퍼플"]},
    # 새로운 색상 추가
}
```

### 검색 로직 조정
`search_tuning.py`에서 점수 가중치 변경:
```python
# 의미 유사도 vs 속성 매칭 비율 조정
combined_score = (similarity_score * 0.7) + (attribute_score * 0.3)
```

## ⚠️ 주의사항

- AWS Bedrock 서비스 사용으로 API 호출 비용 발생
- ChromaDB 데이터는 로컬에 저장됨 (`chroma_db/` 폴더)
- 리랭커 사용 시 추가 API 호출로 응답 시간 증가
- 인터넷 연결 및 AWS 인증 필요