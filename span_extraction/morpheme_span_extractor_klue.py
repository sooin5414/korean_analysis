#!/usr/bin/env python3
"""
형태소 Span Extractor - KLUE-DP 관계 기반

KLUE-DP 관계 라벨 (세종 treebank 기반):
- NP_SBJ: 주어
- NP_OBJ: 목적어
- NP_MOD: 관형어 (N*의)
- NP_AJT: 부사어
- NP_CMP: 보어
- NP_CNJ: 접속
- VP, VP_MOD: 동사구
- VNP, VNP_MOD: 서술명사구
- AP: 부사구
- DP: 관형사
- morph: 어절 내 형태소 연결

품사 기반 규칙:
- JX: 보조사 (은/는) → Topic
- JKS: 주격조사 (이/가) → Subject
- JKO: 목적격조사 (을/를) → Object
- JKB: 부사격조사 (에/에서/로) → Adverbial
- JKG: 관형격조사 (의) → Adjectival (possessive)
- JKC: 보격조사 → Complement
- JKQ: 인용격조사 (라고/고) → Quotation
- ETM: 관형형전성어미 → Adjectival (V*+ETM)
- EC: 연결어미 → Subordinate
- EF: 종결어미 → Main clause
"""

from typing import List, Tuple, Set, Dict, Optional
from collections import defaultdict


class SpanLabels:
    """Span 라벨 상수"""
    # Clauses
    SENT = "Sentence"
    MAIN = "Main_Clause"
    SUB = "Subordinate_Clause"
    DIRECT_Q = "Direct_Quotation"
    INDIRECT_Q = "Indirect_Quotation"

    # Phrases
    TOPIC = "Topic_Phrase"
    SUBJ = "Subject_Phrase"
    SUBJ_SUB = "Subject_Phrase_Subordinate"
    OBJ = "Object_Phrase"
    OBJ_SUB = "Object_Phrase_Subordinate"
    VP = "Verb_Phrase"
    VP_SUB = "Verb_Phrase_Subordinate"
    ADVP = "Adverbial_Phrase"
    ADVP_SUB = "Adverbial_Phrase_Subordinate"
    AP = "Adjectival_Phrase"
    AP_POSS = "Adjectival_Phrase_Possessive"
    NP = "Noun_Phrase"
    COMP = "Complement_Phrase"
    COMP_SUB = "Complement_Phrase_Subordinate"


class MorphemeSpanExtractorKLUE:
    """
    KLUE-DP 관계 기반 Span Extractor

    형태소 단위 입력을 받아서 구/절 추출
    """

    def __init__(self, tokens: List[str], xpos: List[str], arcs: List[int], rels: List[str]):
        """
        Args:
            tokens: 형태소 리스트 ['나', '는', '학교', '에', '간다', '.']
            xpos: 품사 태그 ['NP', 'JX', 'NNG', 'JKB', 'VV+EC', 'SF']
            arcs: head indices (1-indexed, 0=root)
            rels: KLUE-DP 관계 ['morph', 'NP_SBJ', 'morph', 'NP_AJT', 'VP', 'VP']
        """
        self.tokens = tokens
        self.xpos = xpos
        self.arcs = arcs
        self.rels = rels
        self.N = len(tokens)

        # 결과
        self.spans: List[Tuple[str, int, int]] = []

        # 의존 관계 그래프 (children)
        self.children: Dict[int, List[int]] = defaultdict(list)
        for i, h in enumerate(arcs):
            if h > 0:
                self.children[h - 1].append(i)

        # 종속절 정보
        self.subordinate_ranges: List[Tuple[int, int]] = []
        self.subordinate_nodes: Set[int] = set()

    def extract(self) -> List[Tuple[str, int, int]]:
        """Span 추출 메인"""
        self.spans = []

        # ROOT 찾기
        root_idx = self._find_root()
        if root_idx is None:
            return []

        # 1) 인용절 추출
        self._extract_quotations()

        # 2) 종속절 추출 (EC 기반)
        self._extract_subordinate_clauses()

        # 3) 주절 추출
        self._extract_main_clause(root_idx)

        # 4) 구문 추출
        self._extract_phrases()

        # 5) 정리 및 중복 제거
        return self._deduplicate()

    def _find_root(self) -> Optional[int]:
        """ROOT (head=0) 찾기"""
        for i, h in enumerate(self.arcs):
            if h == 0:
                return i
        return None

    # ========================================================================
    # 품사/관계 헬퍼 함수
    # ========================================================================

    def _has_tag(self, idx: int, tag_prefix: str) -> bool:
        """특정 품사 태그가 있는지 확인"""
        if idx < 0 or idx >= self.N:
            return False
        return self.xpos[idx].startswith(tag_prefix)

    def _has_any_tag(self, idx: int, prefixes: tuple) -> bool:
        """여러 품사 중 하나라도 있는지"""
        if idx < 0 or idx >= self.N:
            return False
        return self.xpos[idx].startswith(prefixes)

    def _is_josa(self, idx: int, josa_type: str) -> bool:
        """특정 조사 타입인지 확인"""
        return self._has_tag(idx, josa_type)

    def _is_verbal(self, idx: int) -> bool:
        """동사/형용사/보조용언인지"""
        return self._has_any_tag(idx, ('VV', 'VA', 'VX', 'VCN', 'VCP'))

    def _is_nominal(self, idx: int) -> bool:
        """체언(명사류)인지"""
        return self._has_any_tag(idx, ('NN', 'NP', 'NR', 'XSN'))

    def _is_in_subordinate(self, idx: int) -> bool:
        """종속절 내부인지"""
        return idx in self.subordinate_nodes

    def _find_josa_right(self, idx: int, josa_type: str, max_dist: int = 3) -> Optional[int]:
        """오른쪽에서 조사 찾기 (morph 관계로 연결된 것)"""
        for i in range(idx, min(idx + max_dist, self.N)):
            if self._is_josa(i, josa_type):
                return i
        return None

    def _find_josa_in_eojeol(self, start_idx: int, josa_type: str) -> Optional[int]:
        """어절 내에서 조사 찾기 (morph 관계 따라가기)"""
        # 현재 위치 확인
        if self._is_josa(start_idx, josa_type):
            return start_idx

        # 오른쪽으로 morph 관계 따라가기
        for i in range(start_idx + 1, self.N):
            if self.rels[i] == 'morph' and self.arcs[i] - 1 >= start_idx:
                if self._is_josa(i, josa_type):
                    return i
            elif self.rels[i] != 'morph':
                # 새 어절 시작
                break

        return None

    # ========================================================================
    # 어절/명사구 확장
    # ========================================================================

    def _expand_eojeol_left(self, josa_idx: int) -> int:
        """조사 위치에서 왼쪽으로 어절 시작점 찾기"""
        start = josa_idx
        for i in range(josa_idx - 1, -1, -1):
            # morph 관계로 연결되어 있으면 같은 어절
            if i + 1 < self.N and self.rels[i + 1] == 'morph':
                # arcs[i+1] - 1 == i 이면 연결
                if self.arcs[i + 1] - 1 == i:
                    start = i
                    continue
            # 명사류/접미사면 확장
            if self._is_nominal(i) or self._has_tag(i, 'XS'):
                start = i
            else:
                break
        return start

    def _expand_np_with_modifier(self, josa_idx: int, include_adjectival_clause: bool = False) -> Tuple[int, int]:
        """
        명사구 확장: 조사 위치에서 왼쪽 명사 + 수식어까지 포함

        규칙: N*가 수식을 받는다면 거기까지 모두 포함
        단, 관형절(VP_MOD+ETM)은 별도 Adjectival_Phrase로 추출하므로 기본적으로 제외

        Args:
            josa_idx: 조사 위치
            include_adjectival_clause: True면 관형절도 포함 (Noun_Phrase용)
        """
        # 1. 어절 내 시작점
        eojeol_start = self._expand_eojeol_left(josa_idx)
        start = eojeol_start

        # 2. 왼쪽으로 수식어 확장 (관형사, 복합명사 등)
        # 단, VP_MOD 관형절은 제외 (별도 AP로 추출)
        for i in range(eojeol_start - 1, -1, -1):
            rel = self.rels[i]

            # NP_MOD (관형격 "의"), DP (관형사), NP (복합명사)
            if rel in {'NP_MOD', 'DP', 'NP'}:
                start = self._expand_eojeol_left(i)
                continue

            # VP_MOD + ETM (관형절: "가는", "예쁜")
            # 기본적으로 제외 - 별도 Adjectival_Phrase로 추출
            if rel == 'VP_MOD':
                if include_adjectival_clause:
                    # Noun_Phrase 추출 시에만 포함
                    etm_found = False
                    for j in range(i, min(i + 4, eojeol_start)):
                        if self._has_tag(j, 'ETM'):
                            etm_found = True
                            break
                    if etm_found:
                        clause_start = self._find_clause_start(i)
                        start = clause_start
                        continue
                # 관형절 만나면 중단 (Subject/Object 등에서는 포함 안 함)
                break

            # 관형사(MM)
            if self._has_any_tag(i, ('MM', 'MMA', 'MMD', 'MMN')):
                start = i
                continue

            # 명사류 연속 (복합명사)
            if self._is_nominal(i) and self.rels[i] == 'NP':
                start = i
                continue

            # 그 외는 중단
            break

        return (start, josa_idx)

    def _find_clause_start(self, verb_idx: int) -> int:
        """동사 위치에서 절의 시작점 찾기 (subtree)"""
        nodes = self._get_subtree(verb_idx)
        return min(nodes) if nodes else verb_idx

    def _get_subtree(self, root_idx: int) -> Set[int]:
        """subtree 노드 수집"""
        result = {root_idx}
        stack = [root_idx]

        while stack:
            u = stack.pop()
            for v in self.children[u]:
                if v not in result:
                    result.add(v)
                    stack.append(v)

        return result

    # ========================================================================
    # Clause 추출
    # ========================================================================

    def _extract_quotations(self):
        """인용절 추출 (JKQ: 라고/고)"""
        for i in range(self.N):
            if not self._has_tag(i, 'JKQ'):
                continue

            # 인용 범위 찾기
            quote_end = i
            quote_start = None

            # 직접 인용: 따옴표 찾기
            is_direct = False
            for j in range(i - 1, -1, -1):
                token = self.tokens[j]
                if token in {'"', "'", '"', '"', "'", "'", '「', '」'}:
                    is_direct = True
                    quote_start = j
                    break
                # 동사까지만 탐색
                if self._is_verbal(j):
                    quote_start = j
                    break

            if quote_start is None:
                quote_start = max(0, i - 5)

            label = SpanLabels.DIRECT_Q if is_direct else SpanLabels.INDIRECT_Q
            self.spans.append((label, quote_start, quote_end))

    def _extract_subordinate_clauses(self):
        """종속절 추출 (EC 연결어미 기반)"""
        self.subordinate_ranges = []
        self.subordinate_nodes = set()

        for i in range(self.N):
            # EC (연결어미) 찾기
            if not self._has_tag(i, 'EC'):
                continue

            # EC 앞의 동사 찾기 (morph 관계 따라가기)
            verb_idx = None
            for j in range(i - 1, -1, -1):
                if self._is_verbal(j):
                    verb_idx = j
                    break
                # morph 관계거나 어미(E)/접미사(X)면 계속
                if self.rels[j] == 'morph' or self._has_any_tag(j, ('E', 'X')):
                    continue
                break

            if verb_idx is None:
                # 동사 없으면 EC 자체가 동사에 붙은 경우
                # VP 관계 찾기
                for j in range(i - 1, -1, -1):
                    if self.rels[j] == 'VP' or self._is_verbal(j):
                        verb_idx = j
                        break
                    if self.rels[j] != 'morph':
                        break

            if verb_idx is None:
                continue

            # 종속절 범위: EC를 포함하는 어절까지의 모든 의존 노드
            clause_nodes = set()

            # EC가 붙은 어절의 마지막 형태소 (EC 자체 또는 VP 관계)
            ec_eojeol_end = i
            for j in range(i + 1, self.N):
                if self.rels[j] == 'morph':
                    ec_eojeol_end = j
                else:
                    break

            # EC 어절을 head로 하는 모든 노드 수집 (역방향)
            # 즉, head가 verb_idx ~ ec_eojeol_end 범위를 가리키는 모든 노드
            for j in range(self.N):
                head = self.arcs[j]
                if head > 0 and verb_idx <= head - 1 <= ec_eojeol_end:
                    clause_nodes.add(j)
                    # 그 노드의 subtree도 포함
                    clause_nodes.update(self._get_subtree(j))

            # 동사부터 EC까지도 포함
            for j in range(verb_idx, i + 1):
                clause_nodes.add(j)

            # EC 포함
            clause_nodes.add(i)

            if clause_nodes:
                s, e = min(clause_nodes), i
                self.subordinate_ranges.append((s, e))
                self.subordinate_nodes.update(range(s, e + 1))
                self.spans.append((SpanLabels.SUB, s, e))

    def _extract_main_clause(self, root_idx: int):
        """주절 추출"""
        # 종속절 제외한 나머지
        main_nodes = set(range(self.N)) - self.subordinate_nodes

        # 문장부호 제외
        content_nodes = [i for i in main_nodes if not self._has_any_tag(i, ('SF', 'SP', 'SE', 'SS'))]

        if content_nodes:
            s, e = min(content_nodes), max(content_nodes)
        else:
            s, e = 0, self.N - 1

        # Sentence 전체
        self.spans.append((SpanLabels.SENT, 0, self.N - 1))

        # Main Clause (종속절이 있을 때만)
        if self.subordinate_ranges:
            self.spans.append((SpanLabels.MAIN, s, e))

    # ========================================================================
    # Phrase 추출
    # ========================================================================

    def _extract_phrases(self):
        """구문 추출"""
        self._extract_topic()
        self._extract_subject()
        self._extract_object()
        self._extract_complement()
        self._extract_adverbial()
        self._extract_verb_phrase()
        self._extract_adjectival()
        self._extract_noun_phrase()

    def _extract_topic(self):
        """
        Topic Phrase: N* + JX (은/는)
        N*가 수식을 받는다면 거기까지 모두 포함
        """
        for i in range(self.N):
            if not self._is_josa(i, 'JX'):
                continue

            # 명사구 확장
            s, e = self._expand_np_with_modifier(i)
            self.spans.append((SpanLabels.TOPIC, s, e))

    def _extract_subject(self):
        """
        Subject Phrase: N* + JKS
        N*가 수식을 받는다면 거기까지 모두 포함
        Subordinate 여부 판단
        """
        for i in range(self.N):
            # JKS 조사 또는 NP_SBJ 관계
            is_subject = self._is_josa(i, 'JKS') or self.rels[i] == 'NP_SBJ'
            if not is_subject:
                continue

            # JKS 위치 찾기
            jks_idx = i if self._is_josa(i, 'JKS') else self._find_josa_right(i, 'JKS')
            if jks_idx is None:
                jks_idx = i

            # 명사구 확장
            s, e = self._expand_np_with_modifier(jks_idx)

            # Subordinate 여부
            label = SpanLabels.SUBJ_SUB if self._is_in_subordinate(i) else SpanLabels.SUBJ
            self.spans.append((label, s, e))

    def _extract_object(self):
        """
        Object Phrase: N* + JKO
        N*가 수식을 받는다면 거기까지 모두 포함
        """
        for i in range(self.N):
            # JKO 조사 또는 NP_OBJ 관계
            is_object = self._is_josa(i, 'JKO') or self.rels[i] == 'NP_OBJ'
            if not is_object:
                continue

            # JKO 위치 찾기
            jko_idx = i if self._is_josa(i, 'JKO') else self._find_josa_right(i, 'JKO')
            if jko_idx is None:
                jko_idx = i

            # 명사구 확장
            s, e = self._expand_np_with_modifier(jko_idx)

            # Subordinate 여부
            label = SpanLabels.OBJ_SUB if self._is_in_subordinate(i) else SpanLabels.OBJ
            self.spans.append((label, s, e))

    def _extract_complement(self):
        """
        Complement Phrase: N* + JKC
        N*가 수식을 받는다면 거기까지 모두 포함

        되다/아니다 앞의 보어
        """
        for i in range(self.N):
            # JKC 조사 또는 NP_CMP 관계
            is_comp = self._is_josa(i, 'JKC') or self.rels[i] == 'NP_CMP'
            if not is_comp:
                continue

            # JKC 위치 찾기
            jkc_idx = i if self._is_josa(i, 'JKC') else self._find_josa_right(i, 'JKC')
            if jkc_idx is None:
                jkc_idx = i

            # 명사구 확장
            s, e = self._expand_np_with_modifier(jkc_idx)

            # Subordinate 여부
            label = SpanLabels.COMP_SUB if self._is_in_subordinate(i) else SpanLabels.COMP
            self.spans.append((label, s, e))

    def _extract_adverbial(self):
        """
        Adverbial Phrase: N* + JKB (부사격조사)
        또는 부사(MAG)
        """
        for i in range(self.N):
            # 1. JKB (부사격조사)
            if self._is_josa(i, 'JKB') or self.rels[i] == 'NP_AJT':
                jkb_idx = i if self._is_josa(i, 'JKB') else self._find_josa_right(i, 'JKB')
                if jkb_idx is not None:
                    s, e = self._expand_np_with_modifier(jkb_idx)
                    label = SpanLabels.ADVP_SUB if self._is_in_subordinate(i) else SpanLabels.ADVP
                    self.spans.append((label, s, e))
                continue

            # 2. 부사 (MAG)
            if self._has_tag(i, 'MAG') or self.rels[i] == 'AP':
                label = SpanLabels.ADVP_SUB if self._is_in_subordinate(i) else SpanLabels.ADVP
                self.spans.append((label, i, i))

    def _extract_verb_phrase(self):
        """
        Verb Phrase:
        - EF를 포함하는 경우 → Verb Phrase
        - EC를 포함하는 경우 → Verb Phrase (Subordinate)
        - VX가 붙어있는 경우 앞에 있는 V까지 묶음
        - ETM으로 끝나면 → Adjectival Phrase (VP 아님!)
        """
        processed = set()

        for i in range(self.N):
            if i in processed:
                continue

            # 동사/형용사 찾기
            if not self._is_verbal(i):
                continue

            # VP 확장: 본용언 + 어미 + 보조용언(VX)
            vp_start = i
            vp_end = i
            has_ef = False
            has_ec = False
            has_etm = False

            # 오른쪽으로 확장 (어미/보조용언만, 명사 제외!)
            for j in range(i, self.N):
                tag = self.xpos[j]
                rel = self.rels[j]

                # 동사/형용사/보조용언
                if self._is_verbal(j):
                    vp_end = j
                    continue

                # 어미
                if tag.startswith('E'):
                    vp_end = j
                    if tag.startswith('EF'):
                        has_ef = True
                    elif tag.startswith('EC'):
                        has_ec = True
                    elif tag.startswith('ETM'):
                        has_etm = True
                    continue

                # morph 관계 + 동사/어미류만
                if rel == 'morph' and (self._is_verbal(j) or tag.startswith('E') or tag.startswith('X')):
                    vp_end = j
                    continue

                # 선어말어미(EP), 접미사(XS)
                if tag.startswith(('EP', 'XSV', 'XSA')):
                    vp_end = j
                    continue

                # 명사/조사 만나면 중단!
                break

            # ETM으로 끝나면 VP가 아님 (Adjectival)
            if has_etm:
                processed.update(range(vp_start, vp_end + 1))
                continue

            # 왼쪽으로 확장 (VX 앞의 V)
            for j in range(i - 1, -1, -1):
                if self._is_verbal(j):
                    # morph 또는 VP 관계로 연결된 경우
                    if self.rels[i] == 'morph' or self.rels[i] == 'VP':
                        vp_start = j
                    else:
                        break
                else:
                    break

            # 라벨 결정
            if has_ef:
                label = SpanLabels.VP
            elif has_ec:
                label = SpanLabels.VP_SUB
            else:
                label = SpanLabels.VP_SUB if self._is_in_subordinate(i) else SpanLabels.VP

            self.spans.append((label, vp_start, vp_end))
            processed.update(range(vp_start, vp_end + 1))

    def _extract_adjectival(self):
        """
        Adjectival Phrase:
        - VP_MOD relation을 활용한 관형절 추출
        - JKG가 붙어 있다면 Adjectival Phrase (possessive)
        """
        processed = set()

        # 1. VP_MOD relation 기반 관형절 추출
        for i in range(self.N):
            # ETM/XSV이면서 VP_MOD relation을 가진 경우
            if not (self._has_tag(i, 'ETM') or self._has_tag(i, 'XSV')):
                continue

            if self.rels[i] != 'VP_MOD':
                continue

            # VP_MOD의 head를 찾음 (ETM이 수식하는 명사의 head)
            etm_head_idx = self.arcs[i] - 1 if i < len(self.arcs) and self.arcs[i] > 0 else -1

            # 동사 찾기: ETM 왼쪽에서 모든 verbal 노드 수집
            verb_indices = []
            for j in range(i - 1, -1, -1):
                if self._is_verbal(j):
                    verb_indices.append(j)

            if not verb_indices:
                continue

            # 모든 동사의 subtree를 합침 (보조용언 구조 처리)
            all_clause_nodes = set()
            for verb_idx in verb_indices:
                verb_subtree = self._get_subtree(verb_idx)
                # ETM 이전 노드들만 포함
                verb_subtree_filtered = {n for n in verb_subtree if n <= i}
                all_clause_nodes.update(verb_subtree_filtered)

            # 추가: VP_MOD가 가리키는 명사의 head에 의존하는 주어/목적어도 포함
            # 예: "일에만 몰두하던" - "일"이 "몰두하던"의 부사어
            if etm_head_idx >= 0:
                for j in range(i):
                    if j >= len(self.arcs):
                        continue
                    j_head = self.arcs[j] - 1 if self.arcs[j] > 0 else -1
                    # j가 etm_head를 head로 가지고, 주어/목적어/부사어 관계면 포함
                    if j_head in verb_indices and self.rels[j] in {'NP_SBJ', 'NP_OBJ', 'NP_AJT', 'NP_CMP'}:
                        # 해당 어절 전체 포함
                        eojeol_start = self._expand_eojeol_left(j)
                        for k in range(eojeol_start, j + 1):
                            if k <= i:
                                all_clause_nodes.add(k)

            if not all_clause_nodes:
                all_clause_nodes = {verb_indices[0]}

            clause_start = min(all_clause_nodes)
            clause_end = i

            key = (clause_start, clause_end)
            if key not in processed:
                processed.add(key)
                self.spans.append((SpanLabels.AP, clause_start, clause_end))

        # 2. NP_MOD("의") - 명사구 + "의" 전체를 Adjectival Phrase로
        # "의"는 JKG가 아니라 JX 태그로 나타나며, 관계는 NP_MOD
        for i in range(self.N):
            # "의" 형태소이고 NP_MOD 관계인 경우
            if self.tokens[i] != '의':
                continue
            if i >= len(self.rels) or self.rels[i] != 'NP_MOD':
                continue

            # 왼쪽으로 명사구 확장
            clause_start = i
            for j in range(i - 1, -1, -1):
                # 명사, 관형사, 수사 등 계속 포함
                if self._has_tag(j, 'NN') or self._has_tag(j, 'NP') or self._has_tag(j, 'NR') or self._has_tag(j, 'MM'):
                    clause_start = j
                # morph 관계면 계속 (복합명사, 파생어 등)
                elif j < len(self.rels) and self.rels[j] == 'morph':
                    continue
                # 다른 조사나 구분 만나면 중단
                else:
                    break

            key = (clause_start, i)
            if key not in processed:
                processed.add(key)
                self.spans.append((SpanLabels.AP, clause_start, i))

        # 3. MM("다른", "같은" 등) 관형사
        for i in range(self.N):
            if not self._has_tag(i, 'MM'):
                continue

            # MM 왼쪽으로 확장 (부사 등 포함)
            clause_start = i
            for j in range(i - 1, -1, -1):
                if self._has_tag(j, 'MAG'):  # 부사
                    clause_start = j
                elif j < len(self.rels) and self.rels[j] == 'morph':
                    continue
                else:
                    break

            key = (clause_start, i)
            if key not in processed:
                processed.add(key)
                self.spans.append((SpanLabels.AP, clause_start, i))

        # 4. 부정문 ETM: "지 않은", "지 못한" 등
        for i in range(self.N):
            if self.tokens[i] != '지':
                continue
            if i + 2 >= self.N:
                continue

            # "지 않/못 + ETM" 패턴
            if self.tokens[i + 1] in ['않', '못']:
                if self._has_tag(i + 2, 'ETM') or self._has_tag(i + 2, 'XSV'):
                    # 왼쪽으로 동사/형용사 찾기
                    verb_idx = None
                    for j in range(i - 1, -1, -1):
                        if self._is_verbal(j):
                            verb_idx = j
                            break
                        if j < len(self.rels) and self.rels[j] != 'morph':
                            break

                    if verb_idx is not None:
                        # Subtree 추출
                        clause_nodes = self._get_subtree(verb_idx)
                        clause_nodes = {n for n in clause_nodes if n <= i + 2}
                        if clause_nodes:
                            clause_start = min(clause_nodes)
                            clause_end = i + 2
                            key = (clause_start, clause_end)
                            if key not in processed:
                                processed.add(key)
                                self.spans.append((SpanLabels.AP, clause_start, clause_end))

        # 5. 파생 형용사 ETM: "구체적이ㄴ" (XR + VCP + ETM)
        for i in range(self.N):
            if not self._has_tag(i, 'VCP'):  # 긍정 지정사 "이다"
                continue
            if i + 1 >= self.N:
                continue
            if not (self._has_tag(i + 1, 'ETM') or self._has_tag(i + 1, 'XSV')):
                continue

            # 왼쪽에 어근(XR) 또는 명사 찾기
            clause_start = i
            for j in range(i - 1, -1, -1):
                if self._has_tag(j, 'XR') or self._has_tag(j, 'NN'):
                    clause_start = j
                elif j < len(self.rels) and self.rels[j] == 'morph':
                    continue
                else:
                    break

            clause_end = i + 1
            key = (clause_start, clause_end)
            if key not in processed:
                processed.add(key)
                self.spans.append((SpanLabels.AP, clause_start, clause_end))

        # 6. 보조용언 ETM: "할 수 없는", "하기 좋은" 등
        for i in range(self.N):
            # "수/것" + 보조용언 + ETM 패턴
            if self.tokens[i] in ['수', '것']:
                if i + 2 >= self.N:
                    continue
                # 보조용언 확인
                if self._is_verbal(i + 1):
                    if self._has_tag(i + 2, 'ETM') or self._has_tag(i + 2, 'XSV'):
                        # 왼쪽으로 본동사 찾기
                        verb_idx = None
                        for j in range(i - 1, -1, -1):
                            if self._is_verbal(j):
                                verb_idx = j
                                break

                        if verb_idx is not None:
                            # Subtree 추출
                            clause_nodes = self._get_subtree(verb_idx)
                            clause_nodes = {n for n in clause_nodes if n <= i + 2}
                            if clause_nodes:
                                clause_start = min(clause_nodes)
                                clause_end = i + 2
                                key = (clause_start, clause_end)
                                if key not in processed:
                                    processed.add(key)
                                    self.spans.append((SpanLabels.AP, clause_start, clause_end))

    def _extract_noun_phrase(self):
        """
        Noun Phrase: 명사까지 묶어서 Noun Phrase로 냄
        - 조사가 붙은 경우: 조사 제외한 명사 부분을 NP로
        - 관형절이 붙은 경우: 관형절 포함해서 NP로
        - VCP(이다) 앞의 명사도 NP로
        - 예: "영어로 하는 수업이" → "영어로 하는 수업" (NP) + "수업이" (SP)
        - 예: "요즘 장마철이라" → "요즘 장마철" (NP)
        """
        processed = set()

        # 조사가 붙은 명사구에서 조사 제외한 부분을 NP로
        for i in range(self.N):
            # 조사(JK*, JX) 또는 VCP(이다/아니다) 찾기
            is_josa = self._has_any_tag(i, ('JKS', 'JKO', 'JKB', 'JKG', 'JKC', 'JX'))
            is_copula = self._has_tag(i, 'VCP')  # 이다 (긍정지정사)

            if not is_josa and not is_copula:
                continue

            # 조사 바로 앞이 명사인지 확인
            if i == 0:
                continue

            noun_end = i - 1
            if not self._is_nominal(noun_end) and not self._has_any_tag(noun_end, ('XSN',)):
                # morph로 연결된 명사 찾기
                for j in range(i - 1, -1, -1):
                    if self._is_nominal(j):
                        noun_end = j
                        break
                    if self.rels[j] != 'morph':
                        break

            if noun_end < 0:
                continue

            # 명사구 시작점 찾기 (관형절 포함)
            # include_adjectival_clause=True로 관형절도 포함
            np_start = noun_end

            # 왼쪽으로 확장
            for j in range(noun_end - 1, -1, -1):
                rel = self.rels[j]

                # NP_MOD, DP, NP (복합명사)
                if rel in {'NP_MOD', 'DP', 'NP'}:
                    np_start = self._expand_eojeol_left(j)
                    continue

                # VP_MOD (관형절) - NP에서는 포함
                if rel == 'VP_MOD':
                    # ETM으로 끝나는지 확인
                    etm_found = False
                    for k in range(j, min(j + 5, noun_end)):
                        if self._has_tag(k, 'ETM'):
                            etm_found = True
                            break
                    if etm_found:
                        clause_start = self._find_clause_start(j)
                        np_start = clause_start
                        continue

                # 관형사(MM)
                if self._has_any_tag(j, ('MM', 'MMA', 'MMD', 'MMN')):
                    np_start = j
                    continue

                # 명사류 연속
                if self._is_nominal(j):
                    np_start = j
                    continue

                # morph 관계
                if rel == 'morph':
                    np_start = j
                    continue

                break

            # 중복 체크 및 추가
            key = (np_start, noun_end)
            if key not in processed and np_start <= noun_end:
                processed.add(key)
                self.spans.append((SpanLabels.NP, np_start, noun_end))

    # ========================================================================
    # 정리
    # ========================================================================

    def _deduplicate(self) -> List[Tuple[str, int, int]]:
        """중복 제거 및 정렬"""
        # 동일 span 제거
        seen = set()
        result = []

        for label, s, e in self.spans:
            key = (label, s, e)
            if key not in seen:
                seen.add(key)
                result.append((label, s, e))

        # 정렬: 시작 위치, 길이
        result.sort(key=lambda x: (x[1], x[2] - x[1]))

        return result


# ========================================================================
# 편의 함수
# ========================================================================

def extract_spans_klue(tokens: List[str], xpos: List[str],
                       arcs: List[int], rels: List[str]) -> List[Tuple[str, int, int]]:
    """
    KLUE-DP 관계 기반 span 추출

    Args:
        tokens: 형태소 리스트
        xpos: 품사 태그
        arcs: head indices (1-indexed)
        rels: KLUE-DP 관계 (NP_SBJ, NP_OBJ, VP, morph 등)

    Returns:
        [(label, start, end), ...] (0-indexed, end inclusive)
    """
    extractor = MorphemeSpanExtractorKLUE(tokens, xpos, arcs, rels)
    return extractor.extract()
