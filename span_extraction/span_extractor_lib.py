from typing import List, Set, Dict, Tuple, Optional
from dataclasses import dataclass
from functools import lru_cache
import re


# ============================================================================
# 상수 정의
# ============================================================================

class RelationSets:
    """의존 관계 집합"""
    # VP 확장 허용
    ALLOW_VP = {"aux", "aux:pass", "aux:caus", "cop", "fixed", "flat", 
                "compound", "compound:vv", "dep"}
    
    # VP 확장 차단
    BLOCK_VP = {"nsubj", "csubj", "nsubj:pass", "obj", "iobj", "obl", 
                "nmod", "advmod", "amod", "acl", "acl:relcl", "conj", 
                "cc", "appos", "mark", "case", "det", "punct"}
    
    # 절 관계
    CLAUSE_RELS = {"advcl", "ccomp", "xcomp"}
    
    # 등위 관계
    COORD_RELS = {"conj", "parataxis"}
    
    # 관형절 관계
    ADJ_CLAUSE = {"acl", "acl:relcl", "amod"}


class MorphTags:
    """형태소 태그"""
    VERBAL = ("VV", "VA", "VX", "VCP", "VCN")
    VERBAL_EXT = VERBAL + ("EP", "EC", "ETM", "XSV", "XSA")
    NOMINAL = ("NNG", "NNP", "NNB", "NP", "NR", "SL", "SN", "XPN", "XSN")
    
    # 인용 표지
    TRUE_QUOTES = ("라고", "다고", "냐고", "자고", "라며", "라니까")
    STRIP_CHARS = '"\'.,?!:;()[]{}'


class SpanLabels:
    """스팬 레이블"""
    MAIN = "Main Clause"
    SUB = "Subordinate Clause"
    SENT = "Sentence"
    
    VP = "Verb Phrase"
    VP_SUB = "Verb Phrase (Subordinate)"
    
    AP = "Adjectival Phrase"
    
    ADVP = "Adverbial Phrase"
    ADVP_SUB = "Adverbial Phrase (Subordinate)"
    
    SUBJ = "Subject Phrase"
    SUBJ_SUB = "Subject Phrase (Subordinate)"
    
    OBJ = "Object Phrase"
    OBJ_SUB = "Object Phrase (Subordinate)"
    
    COMP = "Complement Phrase"
    COMP_SUB = "Complement Phrase (Subordinate)"
    
    TOPIC = "Topic Phrase"
    
    DIRECT_Q = "Direct Quotation"
    INDIRECT_Q = "Indirect Quotation"


# ============================================================================
# 유틸리티 클래스
# ============================================================================

@dataclass(frozen=True)
class EojeolGroup:
    """어절 그룹 정보"""
    surface: str
    morph_start: int
    morph_end: int
    
    @classmethod
    def from_dict(cls, d: dict):
        return cls(d["surface"], d["morph_start"], d["morph_end"])


class DependencyGraph:
    """의존 구조 그래프 (캐싱 포함)"""
    
    def __init__(self, heads: List[int], rels: List[str]):
        self.N = len(heads)
        self.heads = heads
        self.rels = [r.split(":", 1)[0] for r in rels]
        
        # 자식 노드 매핑
        self.children: Dict[int, List[int]] = self._build_children()
        
        # 서브트리 캐시
        self._subtree_cache: Dict[int, frozenset] = {}
    
    def _build_children(self) -> Dict[int, List[int]]:
        children = {i: [] for i in range(self.N + 1)}  # 모든 노드 초기화 
        for i, h in enumerate(self.heads, start=1):
            children[h].append(i)
        return children
    
    def get_children(self, node: int) -> List[int]:
        return self.children.get(node, [])
    
    def subtree(self, node: int) -> frozenset:
        """노드를 루트로 하는 서브트리 (캐싱)"""
        if node in self._subtree_cache:
            return self._subtree_cache[node]
        
        # === 범위 체크 ===
        if not (1 <= node <= self.N):
            return frozenset()
        
        result = set()
        stack = [node]
        while stack:
            u = stack.pop()
            if u in result:
                continue
            result.add(u)
            
            # === 완전한 children 접근 
            if u in self.children:
                stack.extend(self.children[u])
        
        frozen = frozenset(result)
        self._subtree_cache[node] = frozen
        return frozen
    
    def get_rel(self, node: int) -> str:
        if not (1 <= node <= self.N):
            return ""
        return self.rels[node - 1]
    
    def get_head(self, node: int) -> int:
        if not (1 <= node <= self.N):
            return 0
        return self.heads[node - 1]


class MorphAnalyzer:
    """형태소 분석 헬퍼"""
    
    def __init__(self, groups: List[dict], xpos: List[str], tokens: List[str] = None):
        self.groups = [EojeolGroup.from_dict(g) for g in groups]
        self.xpos = xpos
        self.tokens = tokens or []
        
        # 캐시
        self._tag_cache: Dict[int, Tuple[str, ...]] = {}
    
    def get_tags(self, ej_idx: int) -> Tuple[str, ...]:
        """어절의 형태소 태그들"""
        if ej_idx in self._tag_cache:
            return self._tag_cache[ej_idx]
        
        g = self.groups[ej_idx - 1]
        tags = tuple(
            self.xpos[k] for k in range(g.morph_start, g.morph_end)
            if k < len(self.xpos)
        )
        self._tag_cache[ej_idx] = tags
        return tags
    
    def has_tag(self, ej_idx: int, prefix: str) -> bool:
        return any(t.startswith(prefix) for t in self.get_tags(ej_idx))
    
    def is_verbal(self, ej_idx: int) -> bool:
        tags = self.get_tags(ej_idx)
        return any(any(t.startswith(p) for p in MorphTags.VERBAL) for t in tags)
    
    def is_verbal_extended(self, ej_idx: int) -> bool:
        tags = self.get_tags(ej_idx)
        return any(any(t.startswith(p) for p in MorphTags.VERBAL_EXT) for t in tags)
    
    def is_nominal(self, ej_idx: int) -> bool:
        tags = self.get_tags(ej_idx)
        return any(any(t.startswith(p) for p in MorphTags.NOMINAL) for t in tags)
    
    def get_surface(self, ej_idx: int) -> str:
        return self.groups[ej_idx - 1].surface
    
    def has_JKB(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "JKB")
    
    def has_JKS(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "JKS")
    
    def has_JKC(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "JKC")
    
    def has_JKO(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "JKO")
    
    def has_JKG(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "JKG")   # 관형격 ‘의’
    
    def has_JX(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "JX")
    
    def has_ETM(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "ETM")
    
    def has_MM(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "MM")
    
    def is_topic(self, ej_idx: int) -> bool:
        """토픽 표지 (은/는)"""
        surf = self.get_surface(ej_idx)
        return self.has_JX(ej_idx) and (surf.endswith("은") or surf.endswith("는"))
    
    def is_number_counter(self, ej_idx: int) -> bool:
    # 수사/수량(엔진마다 SN/NR/NUM 등)
        return self.has_tag(ej_idx, "SN") or self.has_tag(ej_idx, "NR")
    
    def has_any_case(self, ej_idx: int, tag_set: set[str]) -> bool:
        tags = self.get_tags(ej_idx)  # 예: ["NNG", "JKS"]
        # 정확 일치
        if any(t in tag_set for t in tags):
            return True
        # 세분 태그 대응 (JKB-*, JKS-*)
        return any(self.has_tag(ej_idx, base) for base in tag_set)


# ============================================================================
# 인용 구문 탐지
# ============================================================================

class QuotationDetector:
    """직접/간접 인용 탐지"""
    
    def __init__(self, morph: MorphAnalyzer, raw_text: str = None, 
                 morph_char_spans: List[Tuple[int, int]] = None):
        self.morph = morph
        self.raw_text = raw_text
        self.morph_char_spans = morph_char_spans or []
        
    def _forms_tags_of(self, ej_idx: int):
        g = self.morph.groups[ej_idx - 1]
        forms, tags = [], []
        for k in range(g.morph_start, g.morph_end):
            if k >= len(self.morph.xpos):
                continue
            t = self.morph.xpos[k]
            f = (self.morph.tokens[k] if k < len(self.morph.tokens) else "")
            # 따옴표/기호 제거
            f = f.strip(MorphTags.STRIP_CHARS)
            forms.append(f)
            tags.append(t)
        return forms, tags
    
    def is_indirect_marker(self, ej_idx: int) -> bool:
        """간접인용 판단"""
        if ej_idx <= 0:
            return False
        
        forms, tags = self._forms_tags_of(ej_idx)
        
        # === 인용 패턴 직접 체크 ===
        for f, t in zip(forms, tags):
            # JQ/JKQ 태그
            if t.startswith(("JKQ", "JQ")) and f in {"고", "라고", "다고", "냐고", "자고"}:
                return True
            
            # EC 태그 + 인용 패턴 (핵심!)
            if t.startswith("EC") and f in {"라고", "다고", "냐고", "자고"}:
                return True
        
        # === '고'만 있는 경우 (보수적 체크) ===
        Q_ENDERS = {"다", "라", "냐", "자"}
        
        has_simple_go = any(
            t.startswith(("JKQ", "JQ", "EC")) and f == "고"
            for f, t in zip(forms, tags)
        )
        
        if not has_simple_go:
            return False
        
        # 같은 어절에 EF/EC + {다,라,냐,자}
        for f, t in zip(forms, tags):
            if t.startswith(("EF", "EC")) and f in Q_ENDERS:
                return True
        
        # 직전 어절에 EF/EC + {다,라,냐,자}
        prev_idx = ej_idx - 1
        if prev_idx >= 1:
            p_forms, p_tags = self._forms_tags_of(prev_idx)
            if any(t.startswith(("EF", "EC")) and f in Q_ENDERS 
                for f, t in zip(p_forms, p_tags)):
                return True
        
        return False
    
    def clause_has_indirect(self, nodes: Set[int]) -> bool:
        """절 내부에 간접인용 표지가 있는지"""
        return any(self.is_indirect_marker(ej) for ej in nodes)
    
    def find_direct_quotes(self) -> List[Tuple[str, int, int]]:
        """직접인용 스팬 추출 (따옴표 기반)"""
        if not self.raw_text or not self.morph_char_spans:
            return []
        
        # 따옴표 쌍 매칭
        PAIRS = [('"', '"'), ("'", "'"), ("「", "」"), ("『", "』")]
        SYMM = {'"', "'"}
        
        char_spans = self._match_quote_pairs(PAIRS, SYMM)
        
        # 문자 범위 → 어절 범위
        return self._map_char_to_eojeol(char_spans)
    
    def _match_quote_pairs(self, pairs, symm):
        """따옴표 쌍 매칭"""
        openers = {o for o, _ in pairs}
        closer_of = {c: o for o, c in pairs}
        stacks = {o: [] for o, _ in pairs}
        sym_stacks = {s: [] for s in symm}
        
        char_spans = []
        for i, ch in enumerate(self.raw_text):
            # 대칭 따옴표
            if ch in symm:
                if sym_stacks[ch]:
                    s = sym_stacks[ch].pop()
                    if i > s + 1:
                        char_spans.append((s + 1, i))
                else:
                    sym_stacks[ch].append(i)
                continue
            
            # 비대칭 쌍
            if ch in openers:
                stacks[ch].append(i)
            elif ch in closer_of:
                o = closer_of[ch]
                if stacks[o]:
                    s = stacks[o].pop()
                    if i > s + 1:
                        char_spans.append((s + 1, i))
        
        return char_spans
    
    def _map_char_to_eojeol(self, char_spans):
        """문자 범위 → 어절 범위"""
        M = len(self.morph_char_spans)
        morph2ej = [0] * M
        for ej_id, g in enumerate(self.morph.groups, 1):
            for k in range(g.morph_start, g.morph_end):
                if k < M:
                    morph2ej[k] = ej_id
        
        results = []
        for cs, ce in char_spans:
            covered = set()
            for k, (ms, me) in enumerate(self.morph_char_spans):
                if ms < ce and me > cs:  # overlap
                    ej = morph2ej[k]
                    if ej:
                        covered.add(ej)
            
            if covered:
                s_ej = min(covered) - 1
                e_ej = max(covered) - 1
                results.append((SpanLabels.DIRECT_Q, s_ej, e_ej))
        
        return results


# ============================================================================
# 절 추출 로직
# ============================================================================

class ClauseExtractor:
    """절 추출 (종속절/관형절/부사절)"""
    
    def __init__(self, graph: DependencyGraph, morph: MorphAnalyzer,
                 quote_det: QuotationDetector):
        self.graph = graph
        self.morph = morph
        self.quote_det = quote_det
        
        # 절 정보 저장
        self.clause_roots: List[int] = []
        self.clause_nodes: Dict[int, Set[int]] = {}
        self.clause_kind: Dict[int, str] = {}  # "adj", "sub", "quote_indirect"
    
    def extract_all_clauses(self) -> List[Tuple[str, int, int]]:
        """모든 절 추출"""
        # 1) 절 루트 수집
        self.clause_roots = self._collect_clause_roots()
        
        # 2) 각 절의 노드 범위 계산
        for idx, root in enumerate(self.clause_roots):
            nodes = self._get_clause_nodes(root, idx)
            self.clause_nodes[root] = nodes
            
            # 절 종류 판단
            kind = self._determine_clause_kind(root, nodes)
            self.clause_kind[root] = kind
        
        # 3) 스팬 생성
        return self._create_clause_spans()
    

    def _collect_clause_roots(self) -> List[int]:
        roots = []
        
        for i in range(1, self.graph.N + 1):
            head = self.graph.get_head(i)
            rel = self.graph.get_rel(i)
            
            if head == 0:
                continue
            
            # 1. UD 절 라벨
            if rel in RelationSets.CLAUSE_RELS:
                if rel == "advcl":
                    if self.morph.has_MM(i):
                        continue
                    if not self.morph.is_verbal(i):
                        continue
                roots.append(i)
                continue
            
            # 2. EC + 동사형
            if self.morph.is_verbal(i) and self.morph.has_tag(i, "EC"):
                if rel not in {"advmod", "amod", "det"}:
                    roots.append(i)
                continue
            
            # 3. ETM + 동사형
            if self.morph.is_verbal(i) and self.morph.has_ETM(i):

                # === 명사절 패턴(ETM + NNB) → root로 잡지 않음 ===
                head_ej = self.graph.get_head(i)
                if head_ej > 0:
                    tags_head = self.morph.get_tags(head_ej)
                    # head 가 NNB = '줄', '것', '데', '바', '뿐' 등 → 명사절
                    if any(t.startswith("NNB") for t in tags_head):
                        continue  # 🔥 명사절은 절 root 제거

                # === 그 외(진짜 관형절)만 root로 인정 ===
                if head_ej == i:
                    continue
                if self.graph.get_rel(i) == "flat":
                    continue

                roots.append(i)
                continue

            
            # 4. 인용 표지
            if self.quote_det.is_indirect_marker(i):
                roots.append(i)
        
        return sorted(set(roots))
    
    def _get_clause_nodes(self, root: int, idx: int) -> Set[int]:
        """절의 노드 집합 계산"""
        # 1) 서브트리 기본
        nodes = set(self.graph.subtree(root))
        
        # 2) 등위절 제거
        nodes = self._strip_coordination(nodes, root)
        
        # 3) 관형절 특수 처리
        rel = self.graph.get_rel(root)
        if rel.startswith("acl"):
            nodes = self._adjust_for_adj_clause(root, nodes)
        
        # 4) 선행 수식어 흡수
        nodes = self._absorb_preposed_modifiers(root, nodes)
        
        # 5) 경계 조정
        nodes = self._adjust_boundaries(root, nodes, idx)
        
        return nodes
    
    def _strip_coordination(self, nodes: Set[int], head: int) -> Set[int]:
        """등위절 가지 제거"""
        result = nodes.copy()
        for child in self.graph.get_children(head):
            rel = self.graph.get_rel(child)
            if rel in RelationSets.COORD_RELS and child > head:
                result -= self.graph.subtree(child)
        return result
    
    def _adjust_for_adj_clause(self, root: int, nodes: Set[int]) -> Set[int]:
        """관형절 조정: head 명사 제외"""
        head = self.graph.get_head(root)
        if head <= 0:
            return nodes
        
        result = nodes.copy()
        result.discard(head)
        
        # 해당자식 노드만 result.discard(ch)로 뺘가
        for ch in self.graph.get_children(head):
            rel = self.graph.get_rel(ch)
            if rel in {"case", "det", "fixed", "flat", "compound"}:
                result.discard(ch)
        
        return result
    
    def _absorb_preposed_modifiers(self, root: int, nodes: Set[int]) -> Set[int]:
        """선행 수식어 흡수"""
        if not nodes:
            return nodes
        
        left_bound = min(nodes)
        parent = self.graph.get_head(root)
        if parent <= 0:
            return nodes
        
        is_quote = self.quote_det.is_indirect_marker(root)
        result = nodes.copy()
        
        for sibling in self.graph.get_children(parent):
            if sibling == root or sibling >= left_bound:
                continue
            
            rel = self.graph.get_rel(sibling)
            
            # 조건 판단
            is_advmod_obl = rel in {"advmod", "obl"}
            is_quote_clause = is_quote and rel in RelationSets.CLAUSE_RELS
            is_nmod_jkb = rel == "nmod" and self.morph.has_JKB(sibling)
            is_topic = self.morph.is_topic(sibling)
            
            if not (is_advmod_obl or is_quote_clause or is_nmod_jkb or is_topic):
                continue
            
            # 연결 확인
            head_s = self.graph.get_head(sibling)
            linked = (head_s == root or head_s in nodes or 
                     (is_quote and head_s == parent))
            
            if linked:
                result.add(sibling)
        
        return result
    
    def _adjust_boundaries(self, root: int, nodes: Set[int], 
                          idx: int) -> Set[int]:
        """절 경계 조정 (쉼표, 등위, 다음 절)"""
        if not nodes:
            return nodes
        
        # 인용절은 경계 조정 스킵
        is_quote = (self.quote_det.is_indirect_marker(root) or
                   self.quote_det.clause_has_indirect(nodes))
        
        if is_quote:
            return nodes
        
        left = min(nodes)
        right = max(nodes)
        
        # 1) 내부 등위절 컷
        for v in nodes:
            rel = self.graph.get_rel(v)
            if rel not in RelationSets.COORD_RELS:
                continue
            v_min = min(self.graph.subtree(v))
            if v_min > left:
                right = min(right, v_min - 1)
        
        # 2) 내부 쉼표 컷
        for ej in nodes:
            rel = self.graph.get_rel(ej)
            surf = self.morph.get_surface(ej)
            if rel == "punct" and surf in {",", "，"}:
                if ej < right:
                    right = min(right, ej - 1)
        
        # 3) 다음 절 시작점 컷 (거리 충분할 때만)
        if idx + 1 < len(self.clause_roots):
            next_root = self.clause_roots[idx + 1]
            right = min(right, next_root - 1)
        
        # 범위 재계산
        return {ej for ej in nodes if left <= ej <= right}
    
    def _determine_clause_kind(self, root: int, nodes: Set[int]) -> str:
        """절 종류 판단 (관형절/부사절/명사절/인용절)"""

        # === 0) 간접인용 ===
        has_indirect = self.quote_det.clause_has_indirect(nodes)
        if has_indirect:
            return "quote_indirect"

        # === 1) 명사절인지 먼저 체크 ===
        # 조건: 절의 rightmost node가 NNB(줄/것/데/바/뿐 등)
        last = max(nodes)
        tags_last = self.morph.get_tags(last)

        if any(t.startswith("NNB") for t in tags_last):
            # 관형사형(ETM)이 절 내부에 존재해야 명사절
            if any(self.morph.has_ETM(ej) for ej in nodes):
                return "nominal"   

        # === 2) 관형절 ===
        rel = self.graph.get_rel(root)
        if rel.startswith("acl"):
            return "adj"

        # ETM이 있으면 관형절로 승격
        if rel in {"advcl", "ccomp", "xcomp"}:
            if any(self.morph.has_ETM(ej) for ej in nodes):
                return "adj"

        # === 3) 기본은 종속절 ===
        return "sub"

    
    def _create_clause_spans(self) -> List[Tuple[str, int, int]]:
        """절 스팬 생성"""
        spans = []
        
        for root in self.clause_roots:
            nodes = self.clause_nodes[root]
            if not nodes:
                continue
            
            kind = self.clause_kind[root]
            s, e = min(nodes) - 1, max(nodes) - 1
            
            # 간접인용
            if kind == "quote_indirect":
                spans.append((SpanLabels.INDIRECT_Q, s, e))
                spans.append((SpanLabels.SUB, s, e))
                continue
            
            if kind == "nominal":
                continue
            
            if kind == "sub" and self._is_plain_go_coord(nodes):
                continue
            
            spans.append((SpanLabels.SUB, s, e))
        
        return spans
    
    def _is_plain_go_coord(self, nodes: Set[int]) -> bool:
        """-고 등위절 판단 (간접인용 아닐 때)"""
        # 인용 표지 있으면 등위 아님
        if any(self.quote_det.is_indirect_marker(ej) for ej in nodes):
            return False
        
        # 쉼표 있으면 등위 아님
        for ej in nodes:
            rel = self.graph.get_rel(ej)
            surf = self.morph.get_surface(ej)
            if rel == "punct" and surf in {",", "，"}:
                return False
        
        # EC가 '-고'만 있는지 확인
        has_ec = False
        for ej in nodes:
            g = self.morph.groups[ej - 1]
            for k in range(g.morph_start, g.morph_end):
                if k >= len(self.morph.xpos):
                    continue
                tag = self.morph.xpos[k]
                if not tag.startswith("EC"):
                    continue
                
                has_ec = True
                form = (self.morph.tokens[k] if k < len(self.morph.tokens) else "")
                form = form.strip(MorphTags.STRIP_CHARS)
                if form not in {"고", "고요"}:
                    return False
        
        return has_ec


# ============================================================================
# 메인 추출기
# ============================================================================

class KoreanSpanExtractor:
    """한국어 구문 스팬 추출기 (전체)"""
    
    def __init__(self, words_ej, heads_ej, rels_ej, groups, xpos,
                 tokens=None, morph_char_spans=None, raw_text=None,
                 include_subordinate_obj=True):
        
        self.N = len(words_ej)
        self.include_sub_obj = include_subordinate_obj
        
        # 핵심 컴포넌트
        self.graph = DependencyGraph(heads_ej, rels_ej)
        self.morph = MorphAnalyzer(groups, xpos, tokens)
        self.quote_det = QuotationDetector(self.morph, raw_text, morph_char_spans)
        self.clause_ext = ClauseExtractor(self.graph, self.morph, self.quote_det)
        
        # 결과 저장
        self.spans: List[Tuple[str, int, int]] = []
    
    def extract(self) -> List[Tuple[str, int, int]]:
        """전체 추출 파이프라인"""
        # 루트 확인
        if not any(h == 0 for h in self.graph.heads):
            return []
        
        # 1) 직접인용
        self.spans.extend(self.quote_det.find_direct_quotes())
        
        # 2) 종속절
        self.spans.extend(self.clause_ext.extract_all_clauses())
        sub_clauses = self.clause_ext.extract_all_clauses()
        #print(f"종속절 탐지 결과: {sub_clauses}")  # 여기서 비어있어야 하는데 뭔가 나올 것
        
        # 3) 주절
        self._extract_main_clause()
        
        # 4) 구문 (VP, AP, ADVP 등)
        self._extract_phrases()
        
        # 5) 정리
        return self._deduplicate()
    
    def _extract_main_clause(self):
        """주절 추출"""
        # 종속절 노드 합집합
        sub_nodes = set()
        for nodes in self.clause_ext.clause_nodes.values():
            sub_nodes.update(nodes)
        
        all_nodes = set(range(1, self.N + 1))
        
        # === Root 찾기 (먼저) ===
        root = None
        for i in range(1, self.N + 1):
            if self.graph.get_head(i) == 0:
                root = i
                break
        
        if not root:
            self.spans.append((SpanLabels.SENT, 0, self.N - 1))
            return
        
        # === Root는 종속절에서 제외 ===
        sub_nodes.discard(root)
        
        main_nodes = all_nodes - sub_nodes
        
        if not main_nodes:
            self.spans.append((SpanLabels.SENT, 0, self.N - 1))
            return
        
        # 주절 노드 계산 (등위 포함)
        main_nodes = self._grow_with_coord(root) - sub_nodes
        main_nodes.add(root)  # Root는 반드시 포함
        
        # 문장부호 제외
        content = [i for i in main_nodes if self.graph.get_rel(i) != "punct"]
        if content:
            s, e = min(content) - 1, max(content) - 1
        else:
            s, e = 0, self.N - 1
        
        # 레이블
        has_sub_span = any(lab == SpanLabels.SUB for lab, _, _ in self.spans)
        label = SpanLabels.MAIN if has_sub_span else SpanLabels.SENT
        self.spans.append((label, s, e))
        
        # 주절 구문들
        self._extract_main_phrases(root, main_nodes)
        
        # === Root VP 강제 추가 ===
        if self.morph.is_verbal(root):
            has_root_vp = any(
                lab in {SpanLabels.VP, SpanLabels.VP_SUB} and s == root-1 and e == root-1  # ← 정확히 일치
                for lab, s, e in self.spans
            )
            if not has_root_vp:
                self.spans.append((SpanLabels.VP, root-1, root-1))
    
    def _find_main_root(self, sub_nodes: Set[int]) -> int:
        """주절 루트 찾기"""
        # 절 밖 동사
        clause_union = set()
        for nodes in self.clause_ext.clause_nodes.values():
            clause_union.update(nodes)
        
        # ① EF + 동사 (절 밖)
        cands1 = [
            i for i in range(1, self.N + 1)
            if i not in clause_union 
            and self.morph.is_verbal(i) 
            and self.morph.has_tag(i, "EF")
        ]
        if cands1:
            return max(cands1)
        
        # ② 동사 (절 밖)
        cands2 = [
            i for i in range(1, self.N + 1)
            if i not in clause_union and self.morph.is_verbal(i)
        ]
        if cands2:
            return max(cands2)
        
        # ③ EF + 동사 (전체)
        cands3 = [
            i for i in range(1, self.N + 1)
            if self.morph.is_verbal(i) and self.morph.has_tag(i, "EF")
        ]
        if cands3:
            return max(cands3)
        
        # ④ fallback: 의존 루트
        for i in range(1, self.N + 1):
            if self.graph.get_head(i) == 0:
                return i
        
        return 1
    
    def _grow_with_coord(self, root: int) -> Set[int]:
        """등위절 포함 확장"""
        result = set(self.graph.subtree(root))
        rel = self.graph.get_rel(root)
        
        # root가 등위이면 head와 형제들도 포함
        if rel in RelationSets.COORD_RELS:
            head = self.graph.get_head(root)
            if head > 0:
                result |= self.graph.subtree(head)
                for sibling in self.graph.get_children(head):
                    if self.graph.get_rel(sibling) in RelationSets.COORD_RELS:
                        result |= self.graph.subtree(sibling)
        else:
            # root의 등위 자식들 포함
            for child in self.graph.get_children(root):
                if self.graph.get_rel(child) in RelationSets.COORD_RELS:
                    result |= self.graph.subtree(child)
        
        return result
    
    def _extract_main_phrases(self, root: int, main_nodes: Set[int]):
        """주절 구문 추출 (VP, 주어, 목적어 등)"""
        # VP
        vp_nodes = self._expand_vp(root, main_nodes)
        if vp_nodes:
            s, e = min(vp_nodes) - 1, max(vp_nodes) - 1
            self.spans.append((SpanLabels.VP, s, e))
            
        # === 등위절 VP 추가 ===
        for i in main_nodes:
            if self.graph.get_rel(i) in RelationSets.COORD_RELS:
                if self.morph.is_verbal(i):
                    # 이미 VP에 포함되어 있는지 확인
                    has_vp = any(
                        lab == SpanLabels.VP and s <= i-1 <= e
                        for lab, s, e in self.spans
                    )
                    if not has_vp:
                        self.spans.append((SpanLabels.VP, i-1, i-1))
        
        # 주어
        self._extract_subject(main_nodes, SpanLabels.SUBJ)
        
        # 목적어
        self._extract_object(main_nodes, SpanLabels.OBJ)
        
        # 보어
        self._extract_complement(root, main_nodes, False)
        
        # 부사구
        self._extract_adverbial(main_nodes, "")
    
    def _extract_phrases(self):
        """종속절 구문 + 관형구/부사구/토픽"""
        # 종속절 VP
        for root in self.clause_ext.clause_roots:
            nodes = self.clause_ext.clause_nodes[root]
            kind = self.clause_ext.clause_kind[root]
            
            # VP
            vp_nodes = self._expand_vp(root, nodes)
            if vp_nodes:
                s, e = min(vp_nodes) - 1, max(vp_nodes) - 1
                self.spans.append((SpanLabels.VP_SUB, s, e))
            
            # 주어
            self._extract_subject(nodes, SpanLabels.SUBJ_SUB)
            
            # 목적어
            if self.include_sub_obj:
                self._extract_object(nodes, SpanLabels.OBJ_SUB)
            
            # 보어
            self._extract_complement(root, nodes, True)
            
            # 부사구
            self._extract_adverbial(nodes, "")
        
        # 형용사구
        self._extract_adjectival()
        
        # 토픽
        self._extract_topic()
    
    def _expand_vp(self, seed: int, allowed: Set[int]) -> Set[int]:
        """VP 확장"""
        result = {seed}
        stack = [seed]

        while stack:
            u = stack.pop()
            for v in self.graph.get_children(u):
                if v not in allowed or v in result:
                    continue

                rel = self.graph.get_rel(v)

                # 차단 관계
                if rel in RelationSets.BLOCK_VP:
                    continue

                # 허용 관계 + 동사형 체크
                if rel in RelationSets.ALLOW_VP or rel.startswith(("aux", "cop")):
                    if self.morph.is_verbal_extended(v):
                        result.add(v)
                        stack.append(v)

        # 추가: seed의 인접 어절 흡수 (EF/EC 종결어미 등)
        # seed가 동사라면, 바로 옆 어절이 어미(EF, EC, EP)일 경우 VP에 포함
        for candidate in [seed - 1, seed + 1]:
            if candidate < 1 or candidate > self.N:
                continue
            if candidate not in allowed or candidate in result:
                continue

            # 종결어미(EF), 연결어미(EC), 선어말어미(EP) 체크
            tags = self.morph.get_tags(candidate)
            has_ending = any(t.startswith(("EF", "EC", "EP")) for t in tags)

            if has_ending:
                # seed와 인접한지 확인 (사이에 다른 어절 없어야)
                if abs(candidate - seed) == 1:
                    result.add(candidate)

        return result
    
    def _extract_subject(self, nodes: Set[int], label: str):
        """주어 추출"""
        for i in sorted(nodes):
            if not self.morph.has_JKS(i):
                continue
            
            # NP 확장
            np_nodes = self._grow_np(i, nodes)
            if np_nodes:
                s, e = min(np_nodes) - 1, max(np_nodes) - 1
                self.spans.append((label, s, e))
    
    def _grow_np(self, seed: int, allowed: Set[int]) -> Set[int]:
        """명사구 확장"""
        KEEP = {"case", "det", "fixed", "flat", "compound", "nummod", "clf"}
        result = {seed}
        stack = [seed]
        
        while stack:
            u = stack.pop()
            for v in self.graph.get_children(u):
                if v not in allowed or v in result:
                    continue
                if self.graph.get_rel(v) in KEEP:
                    result.add(v)
                    stack.append(v)
        
        return result
    
    def _extract_object(self, nodes: Set[int], label: str):
        """목적어 추출"""
        for i in sorted(nodes):
            rel = self.graph.get_rel(i)

            # 1) UD obj/iobj 관계 체크
            has_obj_rel = rel in {"obj", "iobj"}

            # 2) 목적격 조사 (을/를) 체크
            has_jko = self.morph.has_JKO(i)

            # 3) 의존명사 (NNB) 체크 - "줄", "것", "바" 등
            tags = self.morph.get_tags(i)
            is_dependent_noun = any(t.startswith("NNB") for t in tags)

            # 4) 목적어 판단: (obj/iobj 관계) OR (JKO 조사) OR (의존명사 + 명사형)
            is_object = False

            if has_obj_rel and has_jko:
                # 가장 확실한 목적어: obj 관계 + JKO 조사
                is_object = True
            elif has_jko:
                # JKO 조사만 있어도 목적어로 인정 (보수적)
                # 단, 명사형이어야 함
                if self.morph.is_nominal(i):
                    is_object = True
            elif has_obj_rel:
                # obj 관계만 있어도 목적어로 인정
                is_object = True
            elif is_dependent_noun:
                # 의존명사 (줄, 것, 바 등)가 목적어 역할
                # 예: "가는 줄을" → "줄을" 이 Object_Phrase
                # 조건: NNB + (JKO OR obj 관계)
                if has_jko or rel == "obj":
                    is_object = True
                # NNB 단독은 너무 광범위하므로 조사/관계 필요

            if not is_object:
                continue

            # NP 확장
            np_nodes = self._grow_np(i, nodes)
            if np_nodes:
                s, e = min(np_nodes) - 1, max(np_nodes) - 1
                self.spans.append((label, s, e))
    
    def _extract_complement(self, root: int, nodes: Set[int], is_sub: bool):
        """보어 추출 (VV - 되다 / VCN - 아니다)"""
        
        # --- 0) 노드 범위 가드 (1-based) ---
        n = len(self.morph.groups)
        nodes = {ej for ej in nodes if 1 <= ej <= n}   # 0이나 음수 섞여 있으면 삭제
        
        if not nodes:
            return
        # --- 되다/아니다 찾기 ---
        preds = []
        for ej in nodes:
            surf = self.morph.get_surface(ej)
            tags = self.morph.get_tags(ej)
            is_become = any(t.startswith("VV") for t in tags) and "되" in surf
            is_not = any(t.startswith("VCN") for t in tags)
            if is_become or is_not:
                preds.append(ej)
        
        if not preds:
            return
        
        pred = max(preds)   #가장 오른쪽 서술어를 기본으로 
        
        # 보어 후보 찾기 : JKC 우선, 없으면 JKS
        jkc = [ej for ej in nodes if self.morph.has_JKC(ej) and ej < pred]  #보격(JKC) 우선’인가? 한국어에서 보어는 전통적으로 보격조사로 표지되는 게 정석、 ej < pred 조건: 보어는 보통 서술핵 왼쪽에 온다(기본어순). 오른쪽에 있는 조사 후보는 배제
        jks = [ej for ej in nodes if self.morph.has_JKS(ej) and ej < pred]  #다만 태그셋/분석기 차이로 JKC가 없거나 주격으로 실현되는 경우가 있어 JKS 폴백
        
        comp_ej = max(jkc) if jkc else (max(jks) if jks else None)  #보격조사(JKC) 또는 주격조사(JKS)가 붙어있는 어절의 index
        if not comp_ej:
            return
        
        right_preds = [p for p in preds if p > comp_ej]
        if right_preds:
            pred = min(right_preds)
        
        def _is_np_continuation(ej: int) -> bool:
            # comp_ej 자체는 제외 (이미 격조사 포함)
            if ej == comp_ej:
                return False
            # 명사구를 이어갈 수 있는 어절인지 판단
            if self.morph.has_any_case(ej, {"JX","JKS","JKO","JKB","JKQ", "JKC"}):
                return False
            # 명사/수사/관형/의격(JKG) 구성은 허용
            return (
                self.morph.is_nominal(ej) or              # N*, NR 등
                self.morph.has_JKG(ej) or                 # '의'
                self.morph.has_MM(ej) or                  # 관형사
                self.morph.is_number_counter(ej)          # 수사+의존명사 등 사용자 헬퍼
            )
        
        #보어 범위 확장
        s = e = comp_ej 
         
        # 왼쪽 명사 흡수
        k = comp_ej - 1
        while k >= 1 and k in nodes and _is_np_continuation(k):
            s = k 
            k -= 1
            
        # 오른쪽 확장(pred 직전까지)
        k = comp_ej + 1
        while k < pred and k in nodes and _is_np_continuation(k):
            e = k
            k += 1
        
        label = SpanLabels.COMP_SUB if is_sub else SpanLabels.COMP
        self.spans.append((label, s-1, e-1))
        
        
    
    def _extract_adverbial(self, nodes: Set[int], suffix: str):
        """부사구 추출"""
        for i in sorted(nodes):
            rel = self.graph.get_rel(i)
            is_adv = (rel in {"advmod", "obl", "obl:to", "iobj"} or
                     (rel in {"nmod", "obj"} and self.morph.has_JKB(i)))
            
            if not is_adv:
                continue
            
            advp_nodes = self._grow_np(i, nodes)
            if advp_nodes:
                s, e = min(advp_nodes) - 1, max(advp_nodes) - 1
                self.spans.append((SpanLabels.ADVP + suffix, s, e))
        
    def _extract_adjectival(self):
        """형용사구/관형절 추출 - dependency 무시, 패턴 기반"""
        done = set()
        
        # 모든 명사 위치 기록
        noun_positions = []
        for i in range(1, self.N + 1):
            if any(t.startswith("NN") for t in self.morph.get_tags(i)):
                noun_positions.append(i)
        
        for i in range(1, self.N + 1):
            if not self.morph.has_ETM(i) or self.morph.is_topic(i):
                continue
            
            # Root는 관형절이 될 수 없음
            if self.graph.get_head(i) == 0:
                continue
            
            # 오른쪽 가장 가까운 명사 찾기
            target = None
            for j in range(i + 1, self.N + 1):
                if any(t.startswith("NN") for t in self.morph.get_tags(j)):
                    target = j
                    break
            
            if not target:
                continue
            
            # ===의존명사는 제외===
            #target_tags = self.morph.get_tags(target)
            #if any(t.startswith("NNB") for t in target_tags):
            #    continue
            if not (self.morph.has_ETM(i) or self.morph.has_ADN(i)):
                continue

            # 2) 토픽(JX)은 제외하고 싶으면 별도로 처리
            if self.morph.is_topic(i):
                continue
            # 시작점: 이전 명사 다음
            start = 1
        
            my_nodes = None
            for root in self.clause_ext.clause_roots:
                nodes = self.clause_ext.clause_nodes.get(root, set())
                if i in nodes:
                    my_nodes = nodes
                    break

            if my_nodes:
                start = min(my_nodes)
            else:
                start = i   # fallback

            # 3) 쉼표 차단 등 기존 로직 유지
            for k in range(start, i):
                if self.graph.get_rel(k) == 'punct':
                    start = k + 1

            s = start - 1
            e = i - 1

            if (s, e) not in done:
                self.spans.append((SpanLabels.AP, s, e))
                        

    def _extract_topic(self):
        """토픽 추출"""
        for i in range(1, self.N + 1):
            if self.graph.get_rel(i) == "punct":
                continue
            if self.morph.is_topic(i):
                self.spans.append((SpanLabels.TOPIC, i - 1, i - 1))
    
    def _deduplicate(self) -> List[Tuple[str, int, int]]:
        """중복 제거"""
        # 직접인용 우선
        #print(f"\n=== _deduplicate 시작 ===")
        #print(f"spans 개수: {len(self.spans)}")
        has_direct = any(lab == SpanLabels.DIRECT_Q for lab, _, _ in self.spans)
        #print(f"has_direct = {has_direct}")
        
        if has_direct:
            before = len(self.spans)
            self.spans = [(lab, s, e) for lab, s, e in self.spans 
                        if lab != SpanLabels.INDIRECT_Q]
            after = len(self.spans)
            #print(f"간접인용 제거: {before} → {after}")
        
        # 인용 있으면 절 바 제거
        has_quote = any(lab in {SpanLabels.DIRECT_Q, SpanLabels.INDIRECT_Q} 
                       for lab, _, _ in self.spans)
        if has_quote:
            self.spans = [(lab, s, e) for lab, s, e in self.spans
                         if lab not in {SpanLabels.SENT, SpanLabels.MAIN, SpanLabels.SUB}]
        
        # Main Clause 있으면 Sentence 제거
        has_main = any(lab == SpanLabels.MAIN for lab, _, _ in self.spans)
        if has_main:
            self.spans = [(lab, s, e) for lab, s, e in self.spans 
                         if lab != SpanLabels.SENT]
        
        # 중복/포함 제거
        sorted_spans = sorted(self.spans, key=lambda x: (x[1], -(x[2] - x[1])))
        result = []
        
        for lab, s, e in sorted_spans:
            # 완전 중복
            if any(lab == L and s == S and e == E for L, S, E in result):
                continue
            # 포함 관계
            if any(lab == L and s >= S and e <= E and (s, e) != (S, E) 
                   for L, S, E in result):
                continue
            result.append((lab, s, e))
        
        return result


# ============================================================================
# 어절추출
# ============================================================================

def extract_spans_eojeol_ej(words_ej, heads_ej, rels_ej, groups, xpos,
                            include_subordinate_obj=True,
                            tokens=None, morph_char_spans=None, raw_text=None):

    extractor = KoreanSpanExtractor(
        words_ej, heads_ej, rels_ej, groups, xpos,
        tokens, morph_char_spans, raw_text, include_subordinate_obj
    )
    return extractor.extract


#형태소 단위 파싱을 어절 단위(=한국어 표기 단위) 의존구조로 재매핑
#[(한국에, head=갔다, rel=obl), (같이, head=갔다, rel=advmod), (여행을, head=갔다, rel=obj), (갔다, head=0, rel=root), (., head=갔다, rel=punct)]
def collapse_to_eojeol_arcs_obj(tokens, arcs, rels, groups, xpos): 
    """
    tokens, arcs, rels: 형태소 단위 (M)
    groups: 어절 단위 정보
    xpos: 형태소 품사 정보
    """
    M, E = len(tokens), len(groups)
    
    # 1. 형태소 -> 어절 매핑
    morph2ej = [0] * M
    for ej_id, g in enumerate(groups, 1):
        for i in range(g["morph_start"], g["morph_end"]):
            morph2ej[i] = ej_id

    # 2. 대표 형태소 선택 기준 함수
    def _tag_rank(tag: str):
        if tag.startswith(("NN","NP","NR","VV","VA","VX","VCP","VCN","MM","MAG","MAJ","IC","XR","SN","SL","SH")):
            return 0
        if tag.startswith(("EP","ET","XSV","XSA","XSN")):
            return 1
        return 2 if tag.startswith(("J","E","S")) else 3

    # 3. 각 어절별 후보 형태소 수집
    from collections import defaultdict
    cand = defaultdict(list)
    for i in range(1, M + 1):
        ej_i = morph2ej[i-1]
        if ej_i == 0:
            continue
        h, rel = arcs[i-1], rels[i-1]
        if h == 0:
            cand[ej_i].append(((-1,0,i), i))
            continue
        ej_h = morph2ej[h-1]
        if ej_h != ej_i:
            rank = (_tag_rank(xpos[i-1]), 1 if rel in {"case","mark","punct"} else 0, i)
            cand[ej_i].append((rank, i))

    # 4. Object Phrase 처리
    heads_ej, rels_ej = [0]*E, ["root"]*E
    for ej_i in range(1, E+1):
        if not cand.get(ej_i):
            continue
        best_rank, best_morph_idx = sorted(cand[ej_i], key=lambda x: x[0])[0]
        h, rel = arcs[best_morph_idx-1], rels[best_morph_idx-1]
        heads_ej[ej_i-1] = 0 if h==0 else morph2ej[h-1]
        rels_ej[ej_i-1] = rel

    return [g["surface"] for g in groups], heads_ej, rels_ej
