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

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from biotite.sequence import ProteinSequence
from biotite.sequence.align import SubstitutionMatrix, align_optimal

from demotic.core.io import is_gzip_file, read_gzip_bytes_bounded
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload

MAX_FASTA_BYTES = 64 * 1024 * 1024  # 64 MiB decompressed proteome FASTA safety cap
_NON_ALPHA_RE = re.compile(r"[^A-Z]+")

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


def _read_fasta_sequences(
    path: str | Path,
    *,
    max_bytes: int = MAX_FASTA_BYTES,
) -> dict[str, str]:
    """Read a bounded `.fasta`, `.fa`, or `.fa.gz` proteome file into ``{record_id: sequence}``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Proteome FASTA file not found: {p}")
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be > 0, got {max_bytes}.")
    if is_gzip_file(p):
        raw_text = read_gzip_bytes_bounded(p, max_bytes=max_bytes).decode("utf-8", errors="ignore")
    else:
        fsize = p.stat().st_size
        if fsize > max_bytes:
            raise ValueError(
                f"Proteome FASTA file {str(p)!r} size ({fsize} bytes) exceeds safety cap of {max_bytes} bytes."
            )
        raw_text = p.read_text(encoding="utf-8", errors="ignore")
    seqs: dict[str, list[str]] = {}
    cur_id: str | None = None
    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(">"):
            cur_id = s[1:].split()[0] or f"seq_{len(seqs) + 1}"
            seqs.setdefault(cur_id, [])
        elif cur_id is not None:
            cleaned = _NON_ALPHA_RE.sub("", s.upper())
            if cleaned:
                seqs[cur_id].append(cleaned)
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
    exact_12mer_hits: int = 0
    query_coverage: float = 0.0
    fao_who_flag: bool = False
    domain_homology_flag: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "target_id": self.target_id,
            "exact_6mer_hits": self.exact_6mer_hits,
            "exact_8mer_hits": self.exact_8mer_hits,
            "exact_12mer_hits": self.exact_12mer_hits,
            "local_identity": round(self.local_identity, 4),
            "alignment_length": self.alignment_length,
            "query_coverage": round(self.query_coverage, 4),
            "blosum62_score": self.blosum62_score,
            "query_span": list(self.query_span),
            "target_span": list(self.target_span),
            "fao_who_flag": self.fao_who_flag,
            "domain_homology_flag": self.domain_homology_flag,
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
    high_risk_query_positions: tuple[int, ...]  # 1-based residue positions in high-risk matches
    risk_verdict: SelfSimilarityRisk
    warnings: tuple[str, ...] = ()
    provenance: ProvenanceStamp | None = None
    total_exact_12mer_hits: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "query_length": self.query_length,
            "proteome_source": self.proteome_source,
            "n_reference_proteins": self.n_reference_proteins,
            "max_local_identity": round(self.max_local_identity, 4),
            "total_exact_6mer_hits": self.total_exact_6mer_hits,
            "total_exact_8mer_hits": self.total_exact_8mer_hits,
            "total_exact_12mer_hits": self.total_exact_12mer_hits,
            "risk_verdict": self.risk_verdict,
            "high_risk_query_positions": list(self.high_risk_query_positions),
            "warnings": list(self.warnings),
            "top_hits": [h.to_dict() for h in self.top_hits],
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _clean_protein_seq(seq: str) -> str:
    valid = set("ACDEFGHIKLMNPQRSTVWY")
    return "".join(c for c in seq.upper() if c in valid)


def _mask_noncanonical_for_kmers(seq: str) -> str:
    """Replace non-canonical amino acids (X/U/B/Z) with '*' instead of splicing flanking residues."""
    valid = set("ACDEFGHIKLMNPQRSTVWY")
    return "".join(c if c in valid else "*" for c in seq.upper())


def _extract_spaced_seeds(seq: str) -> set[str]:
    """Extract 4-char spaced seeds (patterns 11011 & 1010101) catching >=60% domain mimics with zero 6-mers."""
    seeds: set[str] = set()
    n = len(seq)
    for i in range(n - 4):
        s0, s1, s3, s4 = seq[i], seq[i + 1], seq[i + 3], seq[i + 4]
        if "*" not in (s0, s1, s3, s4):
            seeds.add("A:" + s0 + s1 + s3 + s4)
    for i in range(n - 6):
        s0, s2, s4, s6 = seq[i], seq[i + 2], seq[i + 4], seq[i + 6]
        if "*" not in (s0, s2, s4, s6):
            seeds.add("B:" + s0 + s2 + s4 + s6)
    return seeds


def _check_fao_who_window(
    trace: Sequence[Sequence[int]] | Any, q_seq: str, t_clean: str, aln_len: int, local_id: float
) -> bool:
    """FAO/WHO Codex Alimentarius criterion on ungapped query windows (>=80 aa @ >=35% or >=35 aa @ >=80%)."""
    # Collapse alignment to per-query-residue match flags (ungapped query window per Codex 2003)
    q_matches: list[int] = [
        1 if (int(ti) >= 0 and q_seq[int(qi)] == t_clean[int(ti)]) else 0
        for qi, ti in trace
        if int(qi) >= 0
    ]
    q_len = len(q_matches)
    if q_len >= 80:
        win80 = sum(q_matches[:80])
        if win80 / 80.0 >= 0.35:
            return True
        for i in range(80, q_len):
            win80 += q_matches[i] - q_matches[i - 80]
            if win80 / 80.0 >= 0.35:
                return True
    if q_len >= 35:
        win35 = sum(q_matches[:35])
        if win35 / 35.0 >= 0.80:
            return True
        for i in range(35, q_len):
            win35 += q_matches[i] - q_matches[i - 35]
            if win35 / 35.0 >= 0.80:
                return True
    return False


def screen_self_similarity(
    query: Pose | str,
    *,
    proteome_fasta: str | Path | None = None,
    reference_sequences: Mapping[str, str] | None = None,
    kmer_sizes: Sequence[int] = (6, 8, 12),
    align_top_n: int = 10,
) -> SelfSimilarityReport:
    """Screen a designed sequence or ``Pose`` against a reference proteome for cross-reactivity/autoimmunity.

    Uses exact 6/8/12-mer + spaced-seed dual prefiltering (surfacing BOTH contiguous peptide
    stretches AND distributed >=60% domain mimics even with zero exact 6-mers/8-mers) followed by
    exact BLOSUM62 Smith-Waterman local alignment and calibrated 3-tier classification:

    - ``high_autoimmunity_risk``: FAO/WHO Codex ungapped window rule (``>=80 aa @ >=35%`` or
      ``>=35 aa @ >=80%``), generator domain-mimicry rule (``>=25 aa & >=60% cov & >=60% id`` or
      ``>=30 aa @ >=60% id``), exact ``>=12-mer``, ``>=3`` exact 8-mers in the same protein, or
      ``>=15 aa @ >=80% id``.
    - ``moderate``: isolated 1–2 exact 8-mer/9-mer hits (chance background across ~20k human
      proteins — advisory, NOT a false-alarm hard rejection) or moderate local similarity.
    - ``low``: no meaningful proteome match.
    """
    if isinstance(query, Pose):
        raw_q = query.sequence().replace("/", "")
    else:
        raw_q = str(query).replace("/", "")
    q_seq = _clean_protein_seq(raw_q)
    if len(q_seq) < 6:
        raise ValueError(
            f"Query sequence must have >= 6 canonical amino acids, got length {len(q_seq)}."
        )

    warnings: list[str] = []
    if proteome_fasta is not None:
        raw_refs = _read_fasta_sequences(proteome_fasta)
        source: ProteomeSource = "custom_fasta"
    elif reference_sequences is not None:
        raw_refs = {str(k): str(v) for k, v in reference_sequences.items() if _clean_protein_seq(v)}
        source = "reference_dict"
    else:
        raw_refs = dict(_HUMAN_SENTINEL_PANEL)
        source = "curated_human_sentinel_panel"
        warnings.append(
            f"Screened against built-in {len(raw_refs)}-protein human sentinel panel only. "
            "Supply a full UniProt Swiss-Prot Human Proteome FASTA via `proteome_fasta=...` for IND-enabling screening."
        )

    if not raw_refs:
        raise ValueError("Reference proteome contains zero valid protein sequences.")

    # Always scan canonical (6, 8, 12) PLUS any custom kmer_sizes requested by the caller!
    requested_ks = sorted({max(4, int(ks)) for ks in kmer_sizes} | {6, 8, 12})
    q_kmers: dict[int, dict[str, list[int]]] = {}
    for k in requested_ks:
        if len(q_seq) < k:
            continue
        kmap: dict[str, list[int]] = defaultdict(list)
        for i in range(len(q_seq) - k + 1):
            kmap[q_seq[i : i + k]].append(i)
        q_kmers[k] = kmap

    k6_map = q_kmers.get(6, {})
    k8_map = q_kmers.get(8, {})
    k12_map = q_kmers.get(12, {})
    extra_ks = [k for k in q_kmers if k not in (6, 8, 12)]
    q_spaced = _extract_spaced_seeds(q_seq)

    hit_counts: list[tuple[int, int, int, int, str]] = []
    total_6 = 0
    total_8 = 0
    total_12 = 0
    risk_positions_0: set[int] = set()

    for tid, raw_tseq in raw_refs.items():
        # Mask non-canonical residues with '*' so k-mers/seeds never splice across X/U gaps
        t_masked = _mask_noncanonical_for_kmers(raw_tseq)
        if len(t_masked) < 6:
            continue
        c6 = 0
        c8 = 0
        c12 = 0
        c_extra = 0
        if k6_map:
            for i in range(len(t_masked) - 5):
                sub = t_masked[i : i + 6]
                if "*" not in sub and sub in k6_map:
                    c6 += 1
        if k8_map and len(t_masked) >= 8:
            for i in range(len(t_masked) - 7):
                sub = t_masked[i : i + 8]
                if "*" not in sub and sub in k8_map:
                    c8 += 1
        if k12_map and len(t_masked) >= 12:
            for i in range(len(t_masked) - 11):
                sub12 = t_masked[i : i + 12]
                if "*" not in sub12 and sub12 in k12_map:
                    c12 += 1
                    for qp in k12_map[sub12]:
                        risk_positions_0.update(range(qp, qp + 12))
        for ek in extra_ks:
            emap = q_kmers[ek]
            if len(t_masked) >= ek:
                for i in range(len(t_masked) - ek + 1):
                    sub = t_masked[i : i + ek]
                    if "*" not in sub and sub in emap:
                        c_extra += 1
        # Spaced-seed overlap catches >=60% domain mimics even when mutations break EVERY exact 6-mer!
        c_spaced = 0
        if q_spaced and len(t_masked) >= 7:
            for i in range(len(t_masked) - 4):
                s0, s1, s3, s4 = t_masked[i], t_masked[i + 1], t_masked[i + 3], t_masked[i + 4]
                if "*" not in (s0, s1, s3, s4) and ("A:" + s0 + s1 + s3 + s4) in q_spaced:
                    c_spaced += 1
            for i in range(len(t_masked) - 6):
                s0, s2, s4, s6 = t_masked[i], t_masked[i + 2], t_masked[i + 4], t_masked[i + 6]
                if "*" not in (s0, s2, s4, s6) and ("B:" + s0 + s2 + s4 + s6) in q_spaced:
                    c_spaced += 1

        total_6 += c6
        total_8 += c8
        total_12 += c12
        domain_signal = c6 * 3 + c_extra * 2 + c_spaced
        if (
            c6 > 0
            or c8 > 0
            or c12 > 0
            or c_extra > 0
            or c_spaced >= 3
            or len(raw_refs) <= align_top_n
        ):
            hit_counts.append((c12, c8, c6, domain_signal, tid))

    # Dual candidate selection: union top-by-long-exact-mer AND top-by-spaced-domain-signal so
    # distributed >=60% domain mimics (even with ZERO exact 6-mers or 8-mers!) are always aligned.
    top_n = max(1, int(align_top_n))
    by_exact = sorted(hit_counts, key=lambda row: (-row[0], -row[1], -row[2], -row[3], row[4]))[
        :top_n
    ]
    by_domain = sorted(hit_counts, key=lambda row: (-row[3], -row[2], -row[1], -row[0], row[4]))[
        :top_n
    ]
    seen_tids: set[str] = set()
    candidates_to_align: list[tuple[int, int, int, int, str]] = []
    for row in (*by_exact, *by_domain):
        if row[4] not in seen_tids:
            seen_tids.add(row[4])
            candidates_to_align.append(row)

    matrix = SubstitutionMatrix.std_protein_matrix()
    q_prot = ProteinSequence(q_seq)
    top_hits: list[SelfSimilarityHit] = []

    for c12, c8, c6, _dsig, tid in candidates_to_align:
        t_clean = _clean_protein_seq(raw_refs[tid])
        if len(t_clean) < 6:
            continue
        t_prot = ProteinSequence(t_clean)
        alns = align_optimal(
            q_prot, t_prot, matrix, gap_penalty=(-10, -1), local=True, max_number=1
        )
        if not alns:
            continue
        aln = alns[0]
        trace = aln.trace
        aln_len = len(trace)
        if aln_len == 0:
            continue
        n_id = sum(
            1 for qi, ti in trace if qi >= 0 and ti >= 0 and q_seq[int(qi)] == t_clean[int(ti)]
        )
        local_id = float(n_id / aln_len)
        q_idxs = [int(qi) for qi, _ in trace if qi >= 0]
        t_idxs = [int(ti) for _, ti in trace if ti >= 0]
        q_span = (min(q_idxs) + 1, max(q_idxs) + 1) if q_idxs else (1, 1)
        t_span = (min(t_idxs) + 1, max(t_idxs) + 1) if t_idxs else (1, 1)
        query_cov = float(len(set(q_idxs)) / max(1, len(q_seq)))

        fao_who = _check_fao_who_window(trace, q_seq, t_clean, aln_len, local_id)
        domain_hom = (aln_len >= 25 and query_cov >= 0.60 and local_id >= 0.60) or (
            aln_len >= 30 and local_id >= 0.60
        )

        if fao_who or domain_hom or c12 >= 1 or c8 >= 3 or (aln_len >= 15 and local_id >= 0.80):
            hrisk: SelfSimilarityRisk = "high_autoimmunity_risk"
            risk_positions_0.update(q_idxs)
        elif c8 >= 1 or c6 >= 3 or (aln_len >= 12 and local_id >= 0.55):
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
                blosum62_score=int(aln.score) if aln.score is not None else 0,
                query_span=q_span,
                target_span=t_span,
                risk=hrisk,
                exact_12mer_hits=c12,
                query_coverage=query_cov,
                fao_who_flag=fao_who,
                domain_homology_flag=domain_hom,
            )
        )

    risk_order = {"high_autoimmunity_risk": 0, "moderate": 1, "low": 2}
    top_hits.sort(
        key=lambda h: (
            risk_order[h.risk],
            -h.blosum62_score,
            -h.exact_12mer_hits,
            -h.exact_8mer_hits,
            -h.local_identity,
        )
    )
    top_hits = top_hits[:top_n]
    max_id = max((h.local_identity for h in top_hits), default=0.0)

    if any(h.risk == "high_autoimmunity_risk" for h in top_hits):
        overall: SelfSimilarityRisk = "high_autoimmunity_risk"
        lead = top_hits[0]
        reasons = []
        if lead.fao_who_flag:
            reasons.append("FAO/WHO Codex match")
        if lead.domain_homology_flag:
            reasons.append(f"domain mimicry ({100 * lead.query_coverage:.0f}% query cov)")
        if lead.exact_12mer_hits >= 1:
            reasons.append(f"{lead.exact_12mer_hits} exact 12-mer(s)")
        if lead.exact_8mer_hits >= 3:
            reasons.append(f"{lead.exact_8mer_hits} clustered 8-mers")
        reason_s = ", ".join(reasons) or "high local identity"
        warnings.append(
            f"High cross-reactivity/autoimmunity risk against `{lead.target_id}` ({reason_s}; "
            f"local_id={100 * lead.local_identity:.1f}% over {lead.alignment_length} aa). "
            f"Mutate non-anchor residues within positions {sorted(p + 1 for p in risk_positions_0)[:10]}."
        )
    elif any(h.risk == "moderate" for h in top_hits):
        overall = "moderate"
        if total_8 > 0 and total_12 == 0:
            warnings.append(
                f"Advisory moderate match: {total_8} isolated exact 8-mer(s) without FAO/WHO, domain-homology, "
                "or 12-mer overlap (expected background in ~20k-protein proteomes; review MHC presentation if clinical)."
            )
    else:
        overall = "low"

    prov = capture_provenance(
        input_sha256=hash_payload({"q_seq": q_seq, "source": source, "n_refs": len(raw_refs)}),
        parameters={"proteome_source": source, "n_reference_proteins": len(raw_refs)},
    )
    return SelfSimilarityReport(
        query_length=len(q_seq),
        proteome_source=source,
        n_reference_proteins=len(raw_refs),
        max_local_identity=max_id,
        total_exact_6mer_hits=total_6,
        total_exact_8mer_hits=total_8,
        top_hits=tuple(top_hits),
        high_risk_query_positions=tuple(sorted(p + 1 for p in risk_positions_0)),
        risk_verdict=overall,
        warnings=tuple(warnings),
        provenance=prov,
        total_exact_12mer_hits=total_12,
    )
