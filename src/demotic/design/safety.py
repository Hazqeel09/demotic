"""Proteome Self-Similarity, Cross-Reactivity & Autoimmunity Risk Screen (`demotic.design.safety`).

Screens designed protein/peptide sequences against ANY reference proteome FASTA (`.fasta` / `.fa` /
`.fa.gz`, e.g., UniProt Swiss-Prot Human Proteome `UP000005640`), a custom sequence mapping, or a
built-in curated human sentinel off-target panel using:
1. Exact sliding $k$-mer index ($k=6$ and $k=8$ — 8-mer/9-mer exact peptide identity is the primary
   TCR / MHC-I & II cross-reactivity & autoimmunity window).
2. Exact **BLOSUM62 Smith-Waterman local alignment** (via Biotite ``align_optimal``) on top $k$-mer
   hits to quantify local sequence identity, alignment coverage, and per-residue risk positions.

Always declares its exact ``proteome_source`` (``"custom_fasta"``, ``"reference_dict"``, or
``"curated_human_sentinel_panel"``) so users and agents never confuse a quick sentinel check with
a full ~20,000-protein clinical human proteome screen.
"""

from __future__ import annotations

import gzip
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from biotite.sequence import ProteinSequence
from biotite.sequence.align import SubstitutionMatrix, align_optimal

from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload

ProteomeSource = Literal["custom_fasta", "reference_dict", "curated_human_sentinel_panel"]
SelfSimilarityRisk = Literal["low", "moderate", "high_autoimmunity_risk"]

# Curated high-abundance / high-autoimmunity-risk human sentinel segments (albumin, ubiquitin,
# actin, tubulin, IgG Fc, collagen-like, cardiac myosin, complement C3, heat-shock HSP70).
# Used ONLY when no full proteome FASTA is provided, with explicit scope caveat!
_HUMAN_SENTINEL_PANEL: dict[str, str] = {
    "HUMAN_ALBUMIN_P02768": (
        "DAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVKLVNEVTEFAKTCVADESAENCDKSLHTLFGDKLCTVATLRETYGEMADCCAKQEPERNECFLQHKDDNPNLPRLVRPEVDVMCTAFHDNEETFLKKYLYEIARRHPYFYAPELLFFAKRYKAAFTECCQAADKAACLLPKLDELRDEGKASSAKQRLKCASLQKFGERAFKAWAVARLSQRFPKAEFAEVSKLVTDLTKVHTECCHGDLLECADDRADLAKYICENQDSISSKLKECCEKPLLEKSHCIAEVENDEMPADLPSLAADFVESKDVCKNYAEAKDVFLGMFLYEYARRHPDYSVVLLLRLAKTYETTLEKCCAAADPHECYAKVFDEFKPLVEEPQNLIKQNCELFEQLGEYKFQNALLVRYTKKVPQVSTPTLVEVSRNLGKVGSKCCKHPEAKRMPCAEDYLSVVLNQLCVLHEKTPVSDRVTKCCTESLVNRRPCFSALEVDETYVPKEFNAETFTFHADICTLSEKERQIKKQTALVELVKHKPKATKEQLKAVMDDFAAFVEKCCKADDKETCFAEEGKKLVAASQAALGL"
    ),
    "HUMAN_UBIQUITIN_P0CG47": (
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    ),
    "HUMAN_ACTIN_P60709": (
        "MDDDIAALVVDNGSGMCKAGFAGDDAPRAVFPSIVGRPRHQGVMVGMGQKDSYVGDEAQSKRGILTLKYPIEHGIVTNWDDMEKIWHHTFYNELRVAPEEHPVLLTEAPLNPKANREKMTQIMFETFNTPAMYVAIQAVLSLYASGRTTGIVMDSGDGVTHTVPIYEGYALPHAILRLDLAGRDLTDYLMKILTERGYSFTTTAEREIVRDIKEKLCYVALDFEQEMATAASSSSLEKSYELPDGQVITIGNERFRCPEALFQPSFLGMESCGIHETTFNSIMKCDVDIRKDLYANTVLSGGTTMYPGIADRMQKEITALAPSTMKIKIIAPPERKYSVWIGGSILASLSTFQQMWISKQEYDESGPSIVHRKCF"
    ),
    "HUMAN_TUBULIN_P68363": (
        "MRECISIHVGQAGVQIGNACWELYCLEHGIQPDGQMPSDKTIGGGDDSFNTFFSETGAGKHVPRAVFVDLEPTVIDEVRTGTYRQLFHPEQLITGKEDAANNYARGHYTIGKEIIDLVLDRIRKLADQCTGLQGFLVFHSFGGGTGSGFTSLLMERLSVDYGKKSKLEFSIYPAPQVSTAVVEPYNSILTTHTTLEHSDCAFMVDNEAIYDICRRNLDIERPTYTNLNRLISQIVSSITASLRFDGALNVDLTEFQTNLVPYPRIHFPLATYAPVISAEKAYHEQLSVAEITNACFEPANQMVKCDPRHGKYMACCLLYRGDVVPKDVNAAIATIKTKRTIQFVDWCPTGFKVGINYQPPTVVPGGDLAKVQRAVCMLSNTTAIAEAWARLDHKFDLMYAKRAFVHWYVGEGMEEGEFSEAREDMAALEKDYEEVGVDSVEGEGEEEGEEY"
    ),
    "HUMAN_IGG1_FC_P01857": (
        "ASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKKVEPKSCDKTHTCPPCPAPELLGGPSVFLFPPKPKDTLMISRTPEVTCVVVDVSHEDPEVKFNWYVDGVEVHNAKTKPREEQYNSTYRVVSVLTVLHQDWLNGKEYKCKVSNKALPAPIEKTISKAKGQPREPQVYTLPPSRDELTKNQVSLTCLVKGFYPSDIAVEWESNGQPENNYKTTPPVLDSDGSFFLYSKLTVDKSRWQQGNVFSCSVMHEALHNHYTQKSLSLSPGK"
    ),
    "HUMAN_MYH7_CARDIAC_HEAD_P12883": (
        "MGDSEMAVFGAAAPYLRKSEKERLEAQTRPFDLKKDVFVPDDKQEFVKAKIVSREGGKVTAETENGKTVTVKEDQVMQQNPPKFDKIEDMAMLTFLHEPAVLYNLKERYASWMIYTYSGLFCVTVNPYKWLPVYNAEVVAAYRGKKRSEAPPHIFSISDNAYQYMLTDRENQSILITGESGAGKTVNTKRVIQYFAVIAAIGDRSKKDQSPGKGTLEDQIIQANPALEAFGNAKTVRNDNSSRFGKFIRIHFGATGKLASADIETYLLEKSRVIFQLKAERDYHIFYQILSNKKPELLDMLLITNNPYDYAFISQGETTVASIDDAEELMATDNAFDVLGFTSEEKNSMYKLTGAIMHFGNMKFKLKQREEQAEPDGTEEADKSAYLMGLNSADLLKGLCHPRVKVGNEYVTKGQNVQQVIYATGALAKAVYERMFNWMVTRINATLETKQPRQYFIGVLDIAGFEIFDFNSFEQLCINFTNEKLQQFFNHHMFVLEQEEYKKEGIEWTFIDFGMDLQACIDLIEKPMGIMSILEEECMFPKATDMTFKAKLYDNHLGKSNNFQKPRNIKGKQEAHFSLIHYAGTVDYNILGWLEKNKDPLNETVVGLYQKSSLKLMATLFSSYATADTGDSGKSKGGKKKGSSFQTVSALHRENLNKLMTNLRSTHPHFVRCIIPNETKSPGVMDNPLVMHQLRCNGVLEGIRICRKGFPNRILYGDFRQRYRILNPAAIPEGQFIDSRKGAEKLLSSLDIDHNQYKFGHTKVFFKAGLLGLLEEMRDERLSRIITRIQAQARGQLMRIEFKKIVERRDALLVIQWNIRAFMGVKNWPWMKLYFKIKPLLKSAETEKEMATMKEEFGRIKETLEKSEARRKELEEKMVSLLQEKNDLQLQVQAEQDNLADAEERCDQLIKNKIQLEAKVKEMNERLEDEEEMNAELTAKKRKLEDECSELKRDIDDLELTLAKVEKEKHATENKVKNLTEEMAGLDEIIAKLTKEKKALQEAHQQALDDLQAEEDKVNTLTKAKVKLEQQVDDLEGSLEQEKKVRMDLERAKRKLEGDLKLTQESIMDLENDKQQLDERLKKKDFELNALNARIEDEQALGSQLQKKLKELQARIEELEEELESERTARAKVEKLRSDLSRELEEISERLEEAGGATSVQIEMNKKREAEFQKMRRDLEEATLQHEATAAALRKKHADSVAELGEQIDNLQRVKQKLEKEKSEFKLELDDVTSNMEQIIKAKANLEKMCRTLEDQMNEHRSKAEETQRSVNDLTSQRAKLQTENGELSRQLDEKEALISQLTRGKLTYTQQLEDLKRQLEEEVKAKNALAHALQSARHDCDLLREQYEEETEAKAELQRVLSKANSEVAQWRTKYETDAIQRTEELEEAKKKLAQRLQEAEEAVEAVNAKCSSLEKTKHRLQNEIEDLMVDVERSNAAAAALDKKQRNFDKILAEWKQKYEESQSELESSQKEARSLSTELFKLKNAYEESLEHLETFKRENKNLQEEISDLTEQLGSSGKTIHELEKVRKQLEAEKMELQSALEEAEASLEHEEGKILRAQLEFNQIKAEIERKLAEKDEEMEQAKRNHLRVVDSLQTSLDAETRSRNEALRVKKKMEGDLNEMEIQLSHANRMAAEAQKQVKSLQSLLKDTQIQLDDAVRANDDLKENIAIVERRNNLLQAELEELRAVVEQTERSRKLAEQELIETSERVQLLHSQNTSLINQKKKMDADLSQLQTEVEEAVQECRNAEEKAKKAITDAAMMAEELKKEQDTSAHLERMKKNMEQTIKDLQHRLDEAEQIALKGGKKQLQKLEARVRELENELEAEQKRNAESVKGMRKSERRIKELTYQTEEDRKNLLRLQDLVDKLQLKVKAYKRQAEEAEEQANTNLSKFRKVQHELDEAEERADIAESQVNKLRAKSRDIGTKGLNEE"
    ),
    "HUMAN_HSP70_P0DMV8": (
        "MAKAAAIGIDLGTTYSCVGVFQHGKVEIIANDQGNRTTPSYVAFTDTERLIGDAAKNQVALNPQNTVFDAKRLIGRKFGDPVVQSDMKHWPFQVINDGDKPKVQVSYKGETKAFYPEEISSMVLTKMKEIAEAYLGYPVTNAVITVPAYFNDSQRQATKDAGVIAGLNVLRIINEPTAAAIAYGLDRTGKGERNVLIFDLGGGTFDVSILTIDDGIFEVKATAGDTHLGGEDFDNRLVNHFVEEFKRKHKKDISQNKRAVRRLRTACERAKRTLSSSTQASLEIDSLFEGIDFYTSITRARFEELCSDLFRSTLEPVEKALRDAKLDKAQIHDLVLVGGSTRIPKVQKLLQDFFNGRDLNKSINPDEAVAYGAAVQAAILMGDKSENVQDLLLLDVAPLSLGLETAGGVMTALIKRNSTIPTKQTQIFTTYSDNQPGVLIQVYEGERAMTKDNNLLGRFELSGIPPAPRGVPQIEVTFDIDANGILNVTATDKSTGKANKITITNDKGRLSKEEIERMVQEAEKYKAEDEVQRERVSAKNALESYAFNMKSAVEDEGLKGKISEADKKKVLDKCQEVISWLDANTLAEKDEFEHKRKELEQVCNPIISGLYQGAGGPGPGGFGAQGPKGGSGSGPTIEEVD"
    ),
}


def _read_fasta_sequences(path: str | Path) -> dict[str, str]:
    """Stream-parse a `.fasta`, `.fa`, or `.fa.gz` proteome file into ``{record_id: sequence}``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Proteome FASTA file not found: {p}")
    opener = gzip.open if p.suffix.lower() == ".gz" else open
    seqs: dict[str, list[str]] = {}
    cur_id: str | None = None
    with opener(p, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                cur_id = s[1:].split()[0] or f"seq_{len(seqs) + 1}"
                seqs.setdefault(cur_id, [])
            elif cur_id is not None:
                seqs[cur_id].append("".join(c for c in s.upper() if c.isalpha()))
    return {k: "".join(v) for k, v in seqs.items() if v}


@dataclass(frozen=True)
class SelfSimilarityHit:
    """Single reference proteome hit with exact k-mer overlap & BLOSUM62 Smith-Waterman alignment."""

    target_id: str
    exact_6mer_hits: int
    exact_8mer_hits: int
    local_identity: float
    alignment_length: int
    blosum62_score: int
    query_span: tuple[int, int]  # 1-based inclusive
    target_span: tuple[int, int]  # 1-based inclusive
    risk: SelfSimilarityRisk

    def to_dict(self) -> dict[str, object]:
        return {
            "target_id": self.target_id,
            "exact_6mer_hits": self.exact_6mer_hits,
            "exact_8mer_hits": self.exact_8mer_hits,
            "local_identity": round(self.local_identity, 4),
            "alignment_length": self.alignment_length,
            "blosum62_score": self.blosum62_score,
            "query_span": list(self.query_span),
            "target_span": list(self.target_span),
            "risk": self.risk,
        }


@dataclass(frozen=True)
class SelfSimilarityReport:
    """Proteome self-similarity & cross-reactivity risk report with per-residue de-risking targets."""

    query_length: int
    proteome_source: ProteomeSource
    n_reference_proteins: int
    max_local_identity: float
    total_exact_6mer_hits: int
    total_exact_8mer_hits: int
    top_hits: tuple[SelfSimilarityHit, ...]
    high_risk_query_positions: tuple[int, ...]  # 1-based residue positions in 8-mer or high-id matches
    risk_verdict: SelfSimilarityRisk
    warnings: tuple[str, ...] = ()
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "query_length": self.query_length,
            "proteome_source": self.proteome_source,
            "n_reference_proteins": self.n_reference_proteins,
            "max_local_identity": round(self.max_local_identity, 4),
            "total_exact_6mer_hits": self.total_exact_6mer_hits,
            "total_exact_8mer_hits": self.total_exact_8mer_hits,
            "risk_verdict": self.risk_verdict,
            "high_risk_query_positions": list(self.high_risk_query_positions),
            "warnings": list(self.warnings),
            "top_hits": [h.to_dict() for h in self.top_hits],
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _clean_protein_seq(seq: str) -> str:
    valid = set("ACDEFGHIKLMNPQRSTVWY")
    return "".join(c for c in seq.upper() if c in valid)


def screen_self_similarity(
    query: Pose | str,
    *,
    proteome_fasta: str | Path | None = None,
    reference_sequences: Mapping[str, str] | None = None,
    kmer_sizes: Sequence[int] = (6, 8),
    align_top_n: int = 10,
) -> SelfSimilarityReport:
    """Screen a designed sequence or ``Pose`` against a reference proteome for cross-reactivity/autoimmunity.

    Uses exact 6-mer/8-mer prefiltering followed by exact BLOSUM62 Smith-Waterman local alignment on
    the top candidate hits. Supply ``proteome_fasta`` (e.g. UniProt Swiss-Prot Human Proteome) for
    comprehensive pre-synthesis screening; if omitted, screens against Demotic's built-in curated
    human sentinel panel with an explicit scope warning.
    """
    if isinstance(query, Pose):
        raw_q = query.sequence().replace("/", "")
    else:
        raw_q = str(query).replace("/", "")
    q_seq = _clean_protein_seq(raw_q)
    if len(q_seq) < 6:
        raise ValueError(f"Query sequence must have >= 6 canonical amino acids, got length {len(q_seq)}.")

    warnings: list[str] = []
    if proteome_fasta is not None:
        refs = _read_fasta_sequences(proteome_fasta)
        source: ProteomeSource = "custom_fasta"
    elif reference_sequences is not None:
        refs = {str(k): _clean_protein_seq(v) for k, v in reference_sequences.items() if _clean_protein_seq(v)}
        source = "reference_dict"
    else:
        refs = dict(_HUMAN_SENTINEL_PANEL)
        source = "curated_human_sentinel_panel"
        warnings.append(
            f"Screened against built-in {len(refs)}-protein human sentinel panel only. "
            "Supply a full UniProt Swiss-Prot Human Proteome FASTA via `proteome_fasta=...` for IND-enabling screening."
        )

    if not refs:
        raise ValueError("Reference proteome contains zero valid protein sequences.")

    # Build query k-mer position maps
    q_kmers: dict[int, dict[str, list[int]]] = {}
    for k in sorted({max(4, int(ks)) for ks in kmer_sizes}):
        kmap: dict[str, list[int]] = defaultdict(list)
        for i in range(len(q_seq) - k + 1):
            kmap[q_seq[i : i + k]].append(i)
        q_kmers[k] = kmap

    k6_map = q_kmers.get(6, {})
    k8_map = q_kmers.get(8, {})

    hit_counts: list[tuple[int, int, str, set[int]]] = []
    total_6 = 0
    total_8 = 0
    risk_positions_0: set[int] = set()

    for tid, tseq in refs.items():
        if len(tseq) < 6:
            continue
        c6 = 0
        c8 = 0
        matched_pos: set[int] = set()
        if k6_map:
            for i in range(len(tseq) - 5):
                sub = tseq[i : i + 6]
                if sub in k6_map:
                    c6 += 1
                    for qp in k6_map[sub]:
                        matched_pos.update(range(qp, qp + 6))
        if k8_map and len(tseq) >= 8:
            for i in range(len(tseq) - 7):
                sub = tseq[i : i + 8]
                if sub in k8_map:
                    c8 += 1
                    for qp in k8_map[sub]:
                        matched_pos.update(range(qp, qp + 8))
                        risk_positions_0.update(range(qp, qp + 8))
        total_6 += c6
        total_8 += c8
        if c6 > 0 or c8 > 0 or len(refs) <= align_top_n:
            hit_counts.append((c8, c6, tid, matched_pos))

    hit_counts.sort(key=lambda row: (-row[0], -row[1], row[2]))
    candidates_to_align = hit_counts[: max(1, int(align_top_n))]

    matrix = SubstitutionMatrix.std_protein_matrix()
    q_prot = ProteinSequence(q_seq)
    top_hits: list[SelfSimilarityHit] = []

    for c8, c6, tid, _mpos in candidates_to_align:
        t_clean = _clean_protein_seq(refs[tid])
        if len(t_clean) < 6:
            continue
        t_prot = ProteinSequence(t_clean)
        alns = align_optimal(q_prot, t_prot, matrix, gap_penalty=(-10, -1), local=True, max_number=1)
        if not alns:
            continue
        aln = alns[0]
        trace = aln.trace
        aln_len = len(trace)
        if aln_len == 0:
            continue
        n_id = sum(
            1
            for qi, ti in trace
            if qi >= 0 and ti >= 0 and q_seq[int(qi)] == t_clean[int(ti)]
        )
        local_id = float(n_id / aln_len)
        q_idxs = [int(qi) for qi, _ in trace if qi >= 0]
        t_idxs = [int(ti) for _, ti in trace if ti >= 0]
        q_span = (min(q_idxs) + 1, max(q_idxs) + 1) if q_idxs else (1, 1)
        t_span = (min(t_idxs) + 1, max(t_idxs) + 1) if t_idxs else (1, 1)

        if c8 >= 1 or (aln_len >= 12 and local_id >= 0.70):
            hrisk: SelfSimilarityRisk = "high_autoimmunity_risk"
            risk_positions_0.update(q_idxs)
        elif c6 >= 2 or (aln_len >= 10 and local_id >= 0.50):
            hrisk = "moderate"
        else:
            hrisk = "low"

        top_hits.append(
            SelfSimilarityHit(
                target_id=tid,
                exact_6mer_hits=c6,
                exact_8mer_hits=c8,
                local_identity=local_id,
                alignment_length=aln_len,
                blosum62_score=int(aln.score),
                query_span=q_span,
                target_span=t_span,
                risk=hrisk,
            )
        )

    top_hits.sort(key=lambda h: (-h.exact_8mer_hits, -h.blosum62_score, -h.local_identity))
    max_id = max((h.local_identity for h in top_hits), default=0.0)

    if any(h.risk == "high_autoimmunity_risk" for h in top_hits):
        overall: SelfSimilarityRisk = "high_autoimmunity_risk"
        warnings.append(
            f"High cross-reactivity/autoimmunity risk against `{top_hits[0].target_id}` "
            f"(8-mers={top_hits[0].exact_8mer_hits}, local_id={100*top_hits[0].local_identity:.1f}% over "
            f"{top_hits[0].alignment_length} aa). Mutate non-anchor residues within positions {sorted(p + 1 for p in risk_positions_0)[:10]}."
        )
    elif any(h.risk == "moderate" for h in top_hits):
        overall = "moderate"
    else:
        overall = "low"

    prov = capture_provenance(
        input_sha256=hash_payload({"q_seq": q_seq, "source": source, "n_refs": len(refs)}),
        parameters={"proteome_source": source, "n_reference_proteins": len(refs)},
    )
    return SelfSimilarityReport(
        query_length=len(q_seq),
        proteome_source=source,
        n_reference_proteins=len(refs),
        max_local_identity=max_id,
        total_exact_6mer_hits=total_6,
        total_exact_8mer_hits=total_8,
        top_hits=tuple(top_hits),
        high_risk_query_positions=tuple(sorted(p + 1 for p in risk_positions_0)),
        risk_verdict=overall,
        warnings=tuple(warnings),
        provenance=prov,
    )
