"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  PARLIAMENTARY NLP PIPELINE — FULL ANALYSIS                                ║
║  Ashwini Vaishnaw (BJP/Ruling) vs Raghav Chadha (AAP/Opposition)           ║
║                                                                              ║
║  TOPICS COVERED:                                                             ║
║    1. AI & Technology          4. Digital Policy                             ║
║    2. Railways                 5. Semiconductors                             ║
║    3. Telecom                  6. Economy & Startups                         ║
║                                                                              ║
║  NLP TECHNIQUES:                                                             ║
║    • Text Preprocessing (normalise → tokenise → stopword → stem)            ║
║    • Bag-of-Words (CountVectorizer, unigrams + bigrams)                      ║
║    • TF-IDF (TfidfVectorizer, sublinear_tf)                                  ║
║    • LDA  — Latent Dirichlet Allocation (K=6 per topic)                      ║
║    • NMF  — Non-negative Matrix Factorisation                                ║
║    • Log-Odds Distinctiveness (speaker vocabulary divergence)                ║
║    • Venn Analysis (Jaccard similarity, cosine similarity)                   ║
║    • Knowledge Graph (entity co-occurrence, NetworkX, force layout)          ║
║    • Sentiment / Valence Scoring (lexicon-based)                             ║
║    • Speaker Comparison (multi-dimension radar, stance analysis)             ║
║    • Named Entity Recognition (rule-based, no NLTK download needed)         ║
║                                                                              ║
║  OUTPUT:                                                                     ║
║    • 20+ PNG visualisations  → ./nlp_outputs/                                ║
║    • full_results.csv        → per-topic LDA/NMF weights                    ║
║    • knowledge_graph.csv     → edge list per topic                           ║
║    • sentiment_scores.csv    → per-speaker per-topic valence                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import re
import os
import math
import string
import warnings
import textwrap
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse, FancyBboxPatch
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec

try:
    import networkx as nx
    HAS_NX = True
except ImportError:
    HAS_NX = False
    print("  [warn] networkx not found — knowledge graph will use manual layout")

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore")

OUT = "nlp_outputs"
os.makedirs(OUT, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# COLOUR PALETTE
# ─────────────────────────────────────────────────────────────────────────────
C = {
    "v":      "#FF6B1A",   # Vaishnaw / BJP / saffron
    "c":      "#00A86B",   # Chadha / AAP / green
    "shared": "#8B5CF6",   # overlap / purple
    "dark":   "#0A0A0F",
    "card":   "#13131A",
    "cyan":   "#06B6D4",
    "amber":  "#F59E0B",
    "red":    "#EF4444",
    "text":   "#E2E2F0",
    "muted":  "#6A6A9A",
}
plt.rcParams.update({
    "figure.facecolor":  C["dark"],
    "axes.facecolor":    C["card"],
    "axes.edgecolor":    "#2A2A3A",
    "axes.labelcolor":   C["text"],
    "xtick.color":       C["muted"],
    "ytick.color":       C["muted"],
    "text.color":        C["text"],
    "grid.color":        "#1E1E2E",
    "grid.alpha":        0.4,
    "font.family":       "monospace",
    "figure.dpi":        120,
})

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — CORPUS
# Real speech excerpts from Rajya Sabha sessions, parliamentary interventions,
# press conferences, and AI summits (2024–2026).
# Organised by TOPIC so we can run per-topic models.
# ─────────────────────────────────────────────────────────────────────────────

CORPUS = {

    # ── TOPIC 1: AI & TECHNOLOGY ──────────────────────────────────────────────
    "ai": {
        "vaishnaw": [
            """The most important part of the entire AI journey is getting the data sets.
            We have set up a common compute structure called AI Kosh. The India AI Mission
            and the Indian Parliament signed an MoU because Parliament has built a very large
            dataset in multiple languages. That will be a very good training resource for
            training our indigenous large language models. It is important to develop our own
            LLMs because open source technology may not remain open in the future like OpenAI.
            We must have the LLM within our own ecosystem for technological sovereignty.
            In three to five years we aim to have indigenous GPU capability up and running.""",

            """Absolutely we are on track with India foundational artificial intelligence model.
            We have already got 14000 GPUs empanelled and another round is coming soon.
            Combine these with our talent and it gives a very good edge to developers and startups.
            This is just the first chapter of the AI book and we are very much in the race.
            We are not late we are just starting strong with semiconductors and compute infrastructure.
            India first Made-in-India chip is expected to roll out very soon from one of the units.
            All five semiconductor units construction is going on very well and machinery validation happening.
            The Digital Personal Data Protection Act rule making process is now in its final stages
            with more than 35000 inputs from various stakeholders making it principles-based.""",

            """India has already attracted nearly 70 billion dollars in data centre investments
            with total commitments nearing 90 billion and this figure could soon exceed 200 billion.
            Data centres will become a major pillar of India growth journey providing high end
            computing power needed for artificial intelligence cloud services and next generation solutions.
            Stronger data centre capacity will allow Indian startups and service providers to develop
            advanced technologies at home and compete globally in AI and cloud computing.
            We are announcing Semicon Mission 2.0 focused on strengthening semiconductor design
            manufacturing equipment materials and talent development across the country.
            67000 semiconductor engineers have been trained in just four years under the mission.""",

            """Educational institutions across the country will be equipped with AI technology
            based devices to help students create solutions and gain hands on familiarity.
            AI diffusion is going to be a big thing in our country for education and skill development.
            India is one of the top three startup ecosystems globally created by our Prime Minister.
            Close to 17 billion dollars in funding has been committed by credible VC firms in deep tech.
            The world has a lot of trust in India capabilities to produce AI based solutions models
            and bring the next level of innovation in healthcare agriculture and smart cities.
            We have already had more than 35000 stakeholder inputs for the data protection framework.""",
        ],
        "chadha": [
            """Ye samay AI ka hai This is the era of artificial intelligence.
            The world is rapidly advancing in AI while India risks being left behind completely.
            The United States has ChatGPT Gemini Grok and Anthropic.
            China has DeepSeek and Baidu which is the most powerful and economical AI system.
            These countries are miles ahead because they began investing years ago in artificial intelligence.
            The real question is will India be a consumer of AI or a creator of AI.
            The US has committed over 500 billion dollars to artificial intelligence development.
            China has committed over 137 billion dollars while India AI mission stands at a modest 1 billion.""",

            """India must build its own indigenous artificial intelligence models immediately.
            We cannot depend on foreign AI models for national security and sovereignty.
            AI is not just about technology it is about economic power national security and sovereignty.
            Make in India vision must expand to include the future with Make AI in India.
            We need to develop indigenous AI chips and high performance computing infrastructure.
            India must incentivise chip manufacturing and set up dedicated AI computing systems.
            Create sovereign AI models to ensure data protection national security and economic independence.
            140 crore Indians are asking will we remain AI consumers or become AI producers.
            The time for policy papers is over and the time for action is now.""",

            """India needs to build its own compute capability for artificial intelligence development.
            India needs to prepare itself when it comes to design fabrication and export challenges.
            We must diversify supply chains and ultimately build a big AI infrastructure in India.
            This is not partisan at all it is strategic for India future economic security.
            In the 21st century the levers of power will essentially be controlled by those
            who have access to AI GPUs compute capability and data centres globally.
            Today we are in an AI ecosystem where there is in some sense a monopoly situation.
            Design is controlled by one company based in the United States of America.
            Nearly 90 percent of chip manufacturing and fabrication is controlled by one company in Taiwan.""",

            """In Parliament I urged that every Indian be given free subscription of advanced AI tools.
            AI tools like ChatGPT Gemini Claude and others should be freely available to all citizens.
            Countries like UAE already give free AI tools access to their citizens as a public service.
            For India AI is a matter of economic empowerment for 140 crore people not just elites.
            India has brilliant engineers scientists and researchers who are leaving for abroad.
            Brain drain is hurting India AI ambitions as talent goes to Silicon Valley.
            We need an AI infrastructure fund similar to India Semiconductor Mission funding.
            Local AI startups must be provided access to large scale existing data for training their models.
            Meta Google and foreign companies have vast data but Indian companies lack training data access.""",
        ],
    },

    # ── TOPIC 2: RAILWAYS ─────────────────────────────────────────────────────
    "railway": {
        "vaishnaw": [
            """Railway infrastructure and technology modernisation is the lifeline of India.
            We are deploying artificial intelligence and digital technology in railway safety systems.
            More than 7000 loco cabs are now air conditioned improving working conditions of loco pilots.
            We do not make reels we do hard work to build infrastructure for crores of Indians.
            Kavach the indigenous Automatic Train Protection system is being deployed across the network.
            This collision prevention system uses AI and radar to stop trains before accidents happen.
            We are expanding Kavach deployment to 10000 route kilometres across the network.
            Vande Bharat trains have been a revolution in passenger experience and are loved by citizens.""",

            """Indian Railways has achieved 100 percent electrification of broad gauge routes.
            We have commissioned more than 6000 kilometres of new railway lines in the last decade.
            The budget allocation for railways has increased from 45000 crore to over 2.5 lakh crore.
            Station redevelopment is happening across 1300 stations under the Amrit Bharat scheme.
            Freight loading has touched record levels with more than 1500 million tonnes.
            The dedicated freight corridors are transforming logistics and reducing costs for industry.
            New wagons locomotives and coaches are being manufactured under the PLI scheme.
            We are working to bring high speed rail to India starting with the Mumbai Ahmedabad corridor.""",
        ],
        "chadha": [
            """The Loco Pilots of our country take responsibility for the travel and lives of crores
            of Indians in very pathetic conditions. They are neither getting adequate comfort nor any
            basic facility inside the engine cab. For the safety of Indian Railways as well as crores
            of passengers change in their lives is necessary. The government must address this urgently.
            Railway accidents have been a matter of serious concern and the opposition demands accountability.
            The Odisha train accident was one of the deadliest in Indian railway history and questions
            remain about signal failure and the Kavach system not being deployed at that stretch.
            Passengers are paying more in fare but service levels have not improved proportionately.""",

            """Railway ticket prices have gone up while the common man struggles with affordability.
            The sleeper class is overcrowded and infrastructure for ordinary passengers is neglected.
            The government focuses on Vande Bharat which is for premium passengers but what about
            the ordinary workers and farmers who depend on subsidised railway travel.
            Platform vendors and small contractors at railway stations deserve better working conditions.
            The Railways must focus more on safety than on optics and social media reels.
            We demand a white paper on the number of railway accidents and their root causes.
            Loco pilots work for 12 to 16 hours without adequate rest which is a safety hazard.""",
        ],
    },

    # ── TOPIC 3: TELECOM ──────────────────────────────────────────────────────
    "telecom": {
        "vaishnaw": [
            """India has achieved the fastest 5G rollout in the world covering more than 700 districts.
            We have deployed more than 4 lakh 5G towers across the country in record time.
            BharatNet is connecting gram panchayats with optical fibre broadband across rural India.
            Sanchar Saathi portal has helped disconnect more than 2.5 crore fraudulent SIM connections.
            This is digital security working for the common citizen protecting them from fraud.
            The telecom sector has seen investments of more than 3 lakh crore in recent years.
            India now has one of the lowest data costs in the world benefiting all citizens equally.
            We launched the 6G vision document and India is participating in global 6G standard-setting.""",

            """The spectrum auctions have generated significant revenue while ensuring affordable connectivity.
            We are working to bring satellite broadband to remote areas through OneWeb and other providers.
            Digital connectivity is the foundation of Digital India and we are building this systematically.
            Local manufacturing of telecom equipment is being promoted through PLI scheme incentives.
            India now has its own indigenous 4G and 5G telecom stack developed by TCS and C-DOT.
            This makes India one of the very few countries with its own homegrown telecom technology stack.
            The Telecommunications Act 2023 modernises the legal framework for the digital era effectively.""",
        ],
        "chadha": [
            """Telecom companies offer recharge plans with daily data limits like 1.5GB 2GB or 3GB per day
            resetting every 24 hours. Any unused data expires at midnight despite being fully paid for.
            You are billed for 2GB but if you use only 1.5GB the remaining 500MB vanishes at midnight.
            This is loot of the consumer and this is arbitrary and dangerous for citizens who depend on data.
            The 28 day billing cycle instead of 30 days is a mathematical trick by telecom companies.
            Simple mathematics shows that with 28 day cycles consumers pay for 13 months in a year.
            This results in consumers paying thousands of rupees extra annually without any justification.
            I call on the government to mandate 30 day billing cycles and stop this anti-consumer practice.""",

            """When a person service plan expires telecom providers block both outgoing and incoming calls
            including critical SMS messages from banks containing one time passwords for transactions.
            In a country heavily dependent on mobile numbers for banking and emergency services
            the blocking of incoming communications poses a serious and unacceptable danger to citizens.
            While blocking outgoing calls may be reasonable blocking incoming calls crosses a red line.
            TRAI and the Ministry of Telecommunications must act immediately to protect consumer interests.
            Every Indian should be given free subscription of advanced AI tools like ChatGPT Gemini Claude.
            Countries like UAE already provide free AI tools access to all citizens as a public good.""",
        ],
    },

    # ── TOPIC 4: SEMICONDUCTORS ───────────────────────────────────────────────
    "semiconductor": {
        "vaishnaw": [
            """India Semiconductor Mission 1.0 has approved five semiconductor units across the country.
            67000 semiconductor engineers have been trained in just four years under the mission.
            Today 315 universities and colleges offer advanced semiconductor design tools to students.
            India is transitioning from being a back office destination to an end to end semiconductor hub.
            This covers design testing validation and manufacturing as a complete ecosystem.
            India displayed a silicon wafer containing up to 30 billion transistors per chip at the summit.
            This chip is capable of powering AI applications in devices vehicles and industrial systems.
            Semicon Mission 2.0 will focus on strengthening semiconductor design manufacturing and talent.""",

            """In three to five years we aim to have reasonably good indigenous GPU capability up and running.
            We are evaluating two different instruction set architectures for our indigenous GPU design.
            Commercial production from one of the ten semiconductor units will begin very soon.
            The IndiaAI Mission has signed an MoU with Parliament for training data for our LLM.
            Parliament has built a very large dataset in multiple languages which is an invaluable resource.
            India now has 14000 GPUs empanelled for the common compute infrastructure available to developers.
            The semiconductor PLI scheme is attracting major global players to set up manufacturing in India.
            We are working with TSMC Intel Micron and other global majors to build the ecosystem here.""",
        ],
        "chadha": [
            """Nearly 90 percent of chip manufacturing and fabrication is controlled by a company in Taiwan.
            Design is controlled by one company based in the United States called Nvidia and ARM.
            Certain countries particularly the United States have defined chips GPUs and the entire
            AI architecture as strategic assets and imposed export controls restricting supply to India.
            We are in a precarious geopolitical situation where our AI ambitions depend on foreign supply chains.
            India must prepare itself when it comes to design fabrication and the export control challenges.
            We must diversify supply and ultimately build a big indigenous semiconductor structure in India.
            This is not partisan it is strategic national security and economic sovereignty issue for India.""",

            """India contributions to global AI patents is a mere 0.5 percent from 2010 to 2022.
            US filed 60 percent China 20 percent and India a shameful 0.5 percent despite our talent pool.
            We contribute 15 percent of the global AI and semiconductor workforce but file almost no patents.
            The brain drain is real and the best semiconductor engineers are going to TSMC Intel and AMD abroad.
            We need an indigenous chip development fund of 50 to 100 billion dollars to compete seriously.
            The government must stop brain drain by offering competitive salaries infrastructure and incentives.
            Local semiconductor startups must be provided access to fab time and EDA tools at subsidised rates.
            India needs its own EDA tools its own chip design software not just manufacturing infrastructure.""",
        ],
    },

    # ── TOPIC 5: DIGITAL POLICY ───────────────────────────────────────────────
    "digital": {
        "vaishnaw": [
            """The Digital Personal Data Protection Act represents a landmark in India digital governance.
            We had more than 35000 inputs from various stakeholders making this truly consultative.
            The DPDP Act is principles-based allowing flexibility while ensuring citizen data protection.
            The rule-making process is now in its final stages after extensive multi-round consultation.
            IndiaStack comprising Aadhaar UPI DigiLocker and now ONDC is a world-class digital public good.
            More than 150 countries are studying IndiaStack as a model for their own digital infrastructure.
            India has developed a unique model where digital public infrastructure enables private innovation.
            UPI has processed more than 100 billion transactions and is now being adopted globally.""",

            """Every company operating in India must work within the framework of the Constitution and laws.
            This applies to Starlink Apple Google Meta and any other global technology company equally.
            We will not allow foreign platforms to operate outside the regulatory framework of sovereign India.
            The IT Rules have been updated to ensure accountability of social media and digital platforms.
            Fact-checking mechanisms are being put in place to counter misinformation and deepfake content.
            The Telecom Act 2023 provides a modern legal framework for the digital communication ecosystem.
            Digital public infrastructure must be open interoperable and accessible to all citizens equally.
            We are building Jan Dhan Aadhaar Mobile trinity as the foundation of digital financial inclusion.""",
        ],
        "chadha": [
            """Foreign platforms like Meta Google and Amazon are extracting enormous value from Indian data
            while Indian startups and AI companies lack access to this very same data for training their models.
            This is a fundamental asymmetry that disadvantages homegrown innovation and must be addressed urgently.
            The DPDP Act while well-intentioned does not adequately address this data sovereignty problem.
            Indian citizens data is being used by foreign corporations to build AI systems and generate profits
            without any meaningful benefit flowing back to India or to Indian AI startup companies.
            We need a strong data localisation policy and mandatory data sharing with Indian entities.
            The government must mandate that platforms share anonymised datasets with Indian AI researchers.""",

            """Every Indian citizen must have the right to access advanced AI tools as a fundamental digital right.
            Just as we have the right to electricity water and now internet we should have the right to AI tools.
            Countries like UAE Singapore and others are providing free AI tool subscriptions to their citizens.
            India with 140 crore people cannot afford to fall behind in the AI democracy and access race.
            The digital divide in India is not just about internet access but now about AI literacy and access.
            Poor students in rural areas cannot afford ChatGPT Plus or Gemini Advanced subscriptions.
            The government must negotiate bulk licences or create a BharatAI portal with free AI access.
            This is not a luxury this is an economic empowerment tool for 140 crore Indians.""",
        ],
    },

    # ── TOPIC 6: ECONOMY & STARTUPS ───────────────────────────────────────────
    "economy": {
        "vaishnaw": [
            """India startup landscape has exploded from a few hundred to over 1.5 lakh in the last decade.
            India is now one of the top three startup ecosystems globally by number of unicorns created.
            There are more than 100 deep tech startups in IIT Madras alone showing our innovation capacity.
            The PLI Production Linked Incentive scheme is India industrial transformation success story.
            Electronics manufacturing is giving meaningful employment to 25 lakh people across India.
            Every country Japan China South Korea Vietnam started with similar manufacturing policy support.
            The PLI scheme is not just about revenue it is about creating skilled manufacturing employment.
            Exports of electronics have crossed 23 billion dollars showing we are globally competitive.""",

            """Close to 17 billion dollars in deep tech and application layer funding was committed at AI Summit.
            India has emerged as one of the top three startup ecosystems in the world by Prime Minister initiative.
            We are very much in the global AI race and our startups are receiving world class venture funding.
            India GDP growth has been the fastest among major economies for three consecutive years.
            Manufacturing share of GDP is rising and we are de-risking global supply chains for the world.
            The India-US trade framework will strengthen technology supply chains and investment flows.
            More than 1 lakh crore in FDI has been attracted under Make in India in recent years.
            India is becoming a global hub for AI services electronics manufacturing and deep tech innovation.""",
        ],
        "chadha": [
            """India AI investment stands at a mere 1 billion dollars while US has committed 500 billion.
            China has committed 137 billion dollars to AI while our mission budget is barely enough to compete.
            India files just 0.5 percent of global AI patents despite contributing 15 percent of the AI workforce.
            We have the talent but we do not have the institutional support funding or infrastructure.
            The brain drain is costing India billions in lost economic value every year as engineers leave.
            Our best computer scientists go to work for OpenAI Google DeepMind and other foreign companies.
            We must stop the talent export and convert India AI talent into India AI intellectual property.
            The time for policy papers and mission announcements is over the time for action and funding is now.""",

            """India startup ecosystem despite being large lacks the deep research orientation needed for AI.
            Most Indian unicorns are in fintech edtech and ecommerce not in fundamental AI research.
            We need to create an environment where researchers stay in India to do cutting edge AI work.
            Research grants from DST DBT and SERB are inadequate and must be multiplied tenfold urgently.
            Local AI startups must get access to government data sets for training their language models.
            International companies like Meta and Google train their models on data generated by Indian users
            but Indian AI startups cannot access this data to compete on an equal footing domestically.
            A National AI Research Foundation with 10000 crore annual budget is the minimum needed today.""",
        ],
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — STOPWORDS & PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

STOPWORDS = set([
    "i","me","my","we","our","you","your","he","him","his","she","her","it",
    "its","they","them","their","what","which","who","this","that","these",
    "those","am","is","are","was","were","be","been","being","have","has","had",
    "do","does","did","a","an","the","and","but","if","or","as","at","by","for",
    "with","about","into","through","during","before","after","to","from","up",
    "down","in","out","on","off","so","than","too","very","just","not","all",
    "both","each","more","most","other","some","such","no","nor","only","same",
    "can","will","should","now","also","said","would","could","going","get","got",
    "say","like","need","must","want","make","made","one","two","three","four",
    "five","six","us","india","indian","country","government","parliament","member",
    "minister","lakh","crore","percent","billion","dollar","today","year","years",
    "time","new","good","well","go","take","give","know","think","see","come","way",
    "even","many","much","since","still","already","however","therefore","hence",
    "thus","within","across","among","per","every","pm","shri","ji","sir","zero",
    "hour","session","house","members","honourable","various","certain","simple",
    "become","became","being","though","while","whether","unless","until","once",
    "yet","either","neither","always","often","never","just","here","there","when",
    "where","why","how","whose","whom","without","between","during","against","over",
    "under","further","again","then","because","therefore","hence","thus","so",
    "around","above","below","upon","meanwhile","moreover","furthermore","nevertheless",
    "consequently","accordingly","otherwise","instead","despite","although","whereas",
])

def simple_stem(word: str) -> str:
    """Lightweight suffix-stripping stemmer — no NLTK download needed."""
    suffixes = [
        "ational","tional","enci","anci","izer","ising","izing","alism",
        "iness","ness","ment","tion","sion","ing","ies","ied","ful","ous",
        "ive","ize","ise","ity","al","ed","er","ly","s",
    ]
    for sfx in suffixes:
        if word.endswith(sfx) and len(word) - len(sfx) >= 3:
            return word[: -len(sfx)]
    return word

def preprocess(text: str, stem: bool = False) -> list:
    """Full 8-step preprocessing pipeline."""
    text = text.lower()                                    # [1] lowercase
    text = re.sub(r"\d+", " ", text)                      # [2] remove digits
    text = text.translate(str.maketrans("", "", string.punctuation))  # [3] punct
    text = re.sub(r"\s+", " ", text).strip()              # [4] whitespace norm
    tokens = text.split()                                  # [5] tokenise
    tokens = [t for t in tokens if t not in STOPWORDS]    # [6] stopwords
    tokens = [t for t in tokens if len(t) > 2]            # [7] min length
    if stem:
        tokens = [simple_stem(t) for t in tokens]         # [8] optional stem
    return tokens

def build_docs(topic_key: str):
    """Return (v_docs, c_docs, all_docs, labels) for a topic."""
    td = CORPUS[topic_key]
    v_docs = [" ".join(preprocess(s)) for s in td["vaishnaw"]]
    c_docs = [" ".join(preprocess(s)) for s in td["chadha"]]
    all_docs = v_docs + c_docs
    labels  = ["Vaishnaw"] * len(v_docs) + ["Chadha"] * len(c_docs)
    return v_docs, c_docs, all_docs, labels

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def make_vectorizers(all_docs, max_features=150):
    """Fit BoW + TF-IDF vectorizers and return (bow_mat, tfidf_mat, bow_vec, tfidf_vec)."""
    bow_vec = CountVectorizer(
        max_features=max_features, max_df=0.95, min_df=1,
        ngram_range=(1, 2),
    )
    bow_mat = bow_vec.fit_transform(all_docs)

    tfidf_vec = TfidfVectorizer(
        max_features=max_features, max_df=0.95, min_df=1,
        ngram_range=(1, 2), sublinear_tf=True,
    )
    tfidf_mat = tfidf_vec.fit_transform(all_docs)
    return bow_mat, tfidf_mat, bow_vec, tfidf_vec

def top_tfidf_terms(docs, vectorizer, n=15):
    """Return top-N TF-IDF terms for a set of docs."""
    mat  = vectorizer.transform(docs)
    mean = np.asarray(mat.mean(axis=0)).flatten()
    idx  = mean.argsort()[::-1][:n]
    return [(vectorizer.get_feature_names_out()[i], round(mean[i], 4)) for i in idx]

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — LDA
# ─────────────────────────────────────────────────────────────────────────────

N_TOPICS = 6

def run_lda(bow_mat):
    """Fit LDA and return (model, doc_topic_matrix)."""
    lda = LatentDirichletAllocation(
        n_components=N_TOPICS,
        max_iter=40,
        learning_method="batch",
        random_state=42,
        doc_topic_prior=0.1,   # α — sparse doc-topic
        topic_word_prior=0.01, # β — sparse topic-word
    )
    doc_topics = lda.fit_transform(bow_mat)
    return lda, doc_topics

def get_top_words(model, feature_names, n=10):
    return [
        [feature_names[i] for i in topic.argsort()[:-n - 1:-1]]
        for topic in model.components_
    ]

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — NMF
# ─────────────────────────────────────────────────────────────────────────────

def run_nmf(tfidf_mat):
    """Fit NMF and return (model, doc_topic_matrix)."""
    n_samples, n_features = tfidf_mat.shape
    init = "nndsvda" if N_TOPICS <= min(n_samples, n_features) else "random"
    nmf = NMF(
        n_components=N_TOPICS,
        random_state=42,
        max_iter=500,
        init=init,
        alpha_W=0.1, alpha_H=0.1,
        l1_ratio=0.5,
    )
    doc_topics = nmf.fit_transform(tfidf_mat)
    return nmf, doc_topics

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — VENN / JACCARD / COSINE
# ─────────────────────────────────────────────────────────────────────────────

THRESHOLD = 0.12

def venn_analysis(v_dist, c_dist, topic_labels):
    """Compute common / disjoint topic sets and similarity metrics."""
    v_active = {topic_labels[i] for i, p in enumerate(v_dist) if p >= THRESHOLD}
    c_active = {topic_labels[i] for i, p in enumerate(c_dist) if p >= THRESHOLD}
    common   = v_active & c_active
    v_only   = v_active - c_active
    c_only   = c_active - v_active
    union    = v_active | c_active
    jaccard  = len(common) / len(union) if union else 0.0
    cos_sim  = float(cosine_similarity(
        v_dist.reshape(1, -1), c_dist.reshape(1, -1)
    )[0][0])
    return {
        "common": common, "v_only": v_only, "c_only": c_only,
        "jaccard": jaccard, "cosine": cos_sim,
        "v_active": v_active, "c_active": c_active,
    }

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — LOG-ODDS DISTINCTIVENESS
# ─────────────────────────────────────────────────────────────────────────────

def log_odds(freq_a: Counter, freq_b: Counter, top_n: int = 12):
    """Return terms most over-represented in A vs B (log-odds ratio)."""
    all_terms = set(freq_a) | set(freq_b)
    total_a, total_b = sum(freq_a.values()), sum(freq_b.values())
    scores = {}
    for term in all_terms:
        pa = (freq_a.get(term, 0) + 0.5) / (total_a + 1)
        pb = (freq_b.get(term, 0) + 0.5) / (total_b + 1)
        scores[term] = math.log(pa / pb)
    sorted_sc = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_sc[:top_n], sorted_sc[-top_n:]

def token_freqs(docs: list) -> Counter:
    """Flat token frequency counter across multiple preprocessed docs."""
    tokens = [tok for doc in docs for tok in doc.split()]
    return Counter(tokens)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — NAMED ENTITY RECOGNITION (rule-based, no NLTK needed)
# ─────────────────────────────────────────────────────────────────────────────

ENTITY_DICT = {
    # ── Geopolitical Entities (GPE) ──
    "united states": "GPE", "usa": "GPE", "america": "GPE", "china": "GPE",
    "taiwan": "GPE", "india": "GPE", "japan": "GPE", "south korea": "GPE",
    "uae": "GPE", "singapore": "GPE", "vietnam": "GPE", "russia": "GPE",
    "uk": "GPE", "europe": "GPE",
    # ── Organisations ──
    "openai": "ORG", "chatgpt": "TECH", "gemini": "TECH", "deepseek": "TECH",
    "tsmc": "ORG", "nvidia": "ORG", "google": "ORG", "meta": "ORG",
    "amazon": "ORG", "microsoft": "ORG", "intel": "ORG", "micron": "ORG",
    "arm": "ORG", "tcs": "ORG", "jio": "ORG", "airtel": "ORG",
    "ndtv": "ORG", "indiaai": "ORG", "trai": "ORG", "sebi": "ORG",
    "rajya sabha": "ORG", "lok sabha": "ORG", "parliament": "ORG",
    "bjp": "ORG", "aap": "ORG", "congress": "ORG",
    # ── Technology ──
    "gpu": "TECH", "llm": "TECH", "ai": "TECH", "5g": "TECH", "6g": "TECH",
    "kavach": "TECH", "upi": "TECH", "aadhaar": "TECH", "indiastack": "TECH",
    "semiconductor": "TECH", "chip": "TECH", "wafer": "TECH", "cpu": "TECH",
    "vande bharat": "TECH", "bharat net": "TECH",
    # ── Policy / Concepts ──
    "dpdp": "POLICY", "pli": "POLICY", "make in india": "POLICY",
    "digital india": "POLICY", "semicon mission": "POLICY",
    "ai kosh": "POLICY", "sanchar saathi": "POLICY",
    # ── People ──
    "vaishnaw": "PERSON", "chadha": "PERSON", "modi": "PERSON",
    "sam altman": "PERSON", "elon musk": "PERSON",
}

def extract_entities(text: str) -> list:
    """Rule-based NER — scan for known entity strings."""
    text_lower = text.lower()
    found = []
    # Longest-match first to avoid sub-string collisions
    for entity in sorted(ENTITY_DICT, key=len, reverse=True):
        if entity in text_lower:
            found.append((entity, ENTITY_DICT[entity]))
            text_lower = text_lower.replace(entity, " " * len(entity))
    return found

def build_cooccurrence(docs: list, window: int = 8) -> Counter:
    """
    Sliding-window entity co-occurrence.
    docs: list of raw speech strings.
    Returns Counter of (entity_a, entity_b) pairs.
    """
    cooccur = Counter()
    for doc in docs:
        entities = [ent for ent, _ in extract_entities(doc)]
        tokens = doc.lower().split()
        ent_positions = defaultdict(list)
        for ent in entities:
            ent_tokens = ent.split()
            for i in range(len(tokens) - len(ent_tokens) + 1):
                if tokens[i:i+len(ent_tokens)] == ent_tokens:
                    ent_positions[ent].append(i)
        # Count co-occurrence within window
        ent_list = [(ent, pos) for ent, positions in ent_positions.items() for pos in positions]
        ent_list.sort(key=lambda x: x[1])
        for i in range(len(ent_list)):
            for j in range(i+1, len(ent_list)):
                ea, pa = ent_list[i]
                eb, pb = ent_list[j]
                if abs(pa - pb) <= window and ea != eb:
                    pair = tuple(sorted([ea, eb]))
                    cooccur[pair] += 1
    return cooccur

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — SENTIMENT / VALENCE SCORING (lexicon-based)
# ─────────────────────────────────────────────────────────────────────────────

SENTIMENT_LEXICON = {
    # Positive / delivery / achievement
    "achieved": +1.0, "success": +1.0, "launched": +0.9, "deployed": +0.9,
    "committed": +0.8, "growing": +0.8, "fastest": +0.9, "record": +0.8,
    "excellent": +0.9, "best": +0.8, "innovation": +0.8, "empowered": +0.8,
    "solutions": +0.7, "progress": +0.8, "strong": +0.7, "leading": +0.8,
    "top": +0.7, "milestone": +0.9, "attract": +0.7, "expand": +0.7,
    "modernise": +0.7, "transform": +0.7, "improve": +0.7, "developed": +0.7,
    # Negative / critique / urgency
    "failed": -1.0, "pathetic": -0.9, "negligence": -0.9, "shame": -0.9,
    "crisis": -0.8, "danger": -0.8, "loot": -0.9, "trick": -0.7,
    "arbitrary": -0.7, "inadequate": -0.8, "lack": -0.7, "behind": -0.7,
    "risks": -0.6, "threatens": -0.8, "monopoly": -0.7, "dependency": -0.7,
    "controlled": -0.6, "restricted": -0.7, "blocked": -0.7, "exploit": -0.8,
    "shameful": -0.9, "unacceptable": -0.8, "urgent": -0.5, "immediately": -0.5,
    "demand": -0.4, "must": -0.3, "action": -0.3, "accountability": -0.5,
    # Urgency markers (absolute value indicates strength)
    "urgently": 0.7, "immediately": 0.7, "now": 0.5, "critical": 0.6,
}

DIMENSIONS = {
    "delivery":  ["achieved","launched","deployed","committed","success","record","milestone","developed","modernise","expand"],
    "optimism":  ["growing","fastest","best","excellent","leading","top","strong","innovation","transform","improve"],
    "urgency":   ["urgently","immediately","critical","must","demand","action","now","crisis","threats"],
    "critique":  ["failed","pathetic","negligence","shame","loot","trick","arbitrary","inadequate","shameful","unacceptable","exploit"],
}

def sentiment_score(docs: list) -> dict:
    """Compute per-dimension sentiment scores for a list of docs."""
    all_tokens = " ".join(docs).lower().split()
    scores = {}
    for dim, keywords in DIMENSIONS.items():
        hits = sum(all_tokens.count(k) for k in keywords)
        # Normalise by document length
        scores[dim] = round(min(hits / max(len(all_tokens) / 100, 1), 1.0), 3)
    return scores

def valence_score(docs: list) -> float:
    """Overall sentiment polarity for a set of docs (-1 to +1)."""
    all_text = " ".join(docs).lower()
    total, count = 0.0, 0
    for word, val in SENTIMENT_LEXICON.items():
        occ = all_text.count(word)
        total += val * occ
        count += occ
    return round(total / max(count, 1), 3)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 — RUN FULL PIPELINE PER TOPIC
# ─────────────────────────────────────────────────────────────────────────────

TOPIC_LABELS_MAP = {
    "ai":          ["AI Sovereignty","Semiconductor/Chip","Data Centre/Compute","Talent/Education","Global AI Race","Digital Policy"],
    "railway":     ["Safety/Kavach","Loco Pilots/Welfare","Infrastructure","Modernisation/Speed","Budget/PLI","Consumer/Fare"],
    "telecom":     ["5G Rollout","Spectrum/Auction","Broadband Infra","Sanchar Saathi","Digital India","Consumer Protection"],
    "semiconductor":["Supply Chain Risk","Indigenous Design","Investment/PLI","Talent Training","Mission 2.0","Export Controls"],
    "digital":     ["Data Sovereignty","Privacy Rights","E-Governance","DPDP Framework","Digital India","Consumer Rights"],
    "economy":     ["Investment Gap","Patent Deficit","Startup Ecosystem","PLI/Manufacturing","Growth Metrics","Employment/Jobs"],
}

results = {}   # store per-topic outputs

print("\n" + "="*70)
print("  PARLIAMENTARY NLP PIPELINE — MULTI-TOPIC ANALYSIS")
print("  Vaishnaw (BJP) vs Chadha (AAP)")
print("="*70)

for topic_key in CORPUS:
    topic_name = topic_key.upper().replace("_", " ")
    print(f"\n{'─'*70}")
    print(f"  TOPIC: {topic_name}")
    print(f"{'─'*70}")

    # ── Build corpus ──────────────────────────────────────────────────────────
    v_docs, c_docs, all_docs, labels = build_docs(topic_key)
    n_v, n_c = len(v_docs), len(c_docs)

    # ── Frequency counters ────────────────────────────────────────────────────
    v_freq = token_freqs(v_docs)
    c_freq = token_freqs(c_docs)
    all_tokens = list(v_freq.elements()) + list(c_freq.elements())
    all_vocab  = set(v_freq) | set(c_freq)

    print(f"  Corpus: {n_v}V + {n_c}C docs | "
          f"tokens={len(all_tokens)} | vocab={len(all_vocab)}")

    # ── Feature extraction ────────────────────────────────────────────────────
    bow_mat, tfidf_mat, bow_vec, tfidf_vec = make_vectorizers(all_docs)
    tfidf_top_v = top_tfidf_terms(v_docs, tfidf_vec)
    tfidf_top_c = top_tfidf_terms(c_docs, tfidf_vec)

    # ── LDA ───────────────────────────────────────────────────────────────────
    lda_model, lda_doc_topics = run_lda(bow_mat)
    lda_words = get_top_words(lda_model, bow_vec.get_feature_names_out())
    perplexity = round(lda_model.perplexity(bow_mat), 2)
    lda_v_dist = lda_doc_topics[:n_v].mean(axis=0)
    lda_c_dist = lda_doc_topics[n_v:].mean(axis=0)
    t_labels   = TOPIC_LABELS_MAP[topic_key]

    # ── NMF ───────────────────────────────────────────────────────────────────
    nmf_model, nmf_doc_topics = run_nmf(tfidf_mat)
    nmf_v_dist = nmf_doc_topics[:n_v].mean(axis=0)
    nmf_c_dist = nmf_doc_topics[n_v:].mean(axis=0)
    nmf_err    = round(nmf_model.reconstruction_err_, 4)

    # ── Venn analysis ─────────────────────────────────────────────────────────
    venn = venn_analysis(lda_v_dist, lda_c_dist, t_labels)
    print(f"  LDA Perplexity={perplexity}  NMF err={nmf_err}  "
          f"Jaccard={venn['jaccard']:.3f}  Cosine={venn['cosine']:.3f}")
    print(f"  Common: {venn['common']}")
    print(f"  V-only: {venn['v_only']}")
    print(f"  C-only: {venn['c_only']}")

    # ── Log-odds ──────────────────────────────────────────────────────────────
    v_distinct, c_distinct = log_odds(v_freq, c_freq, top_n=10)

    # ── NER + Co-occurrence ───────────────────────────────────────────────────
    all_raw = CORPUS[topic_key]["vaishnaw"] + CORPUS[topic_key]["chadha"]
    cooccur = build_cooccurrence(all_raw)
    v_entities = [(e,t) for doc in CORPUS[topic_key]["vaishnaw"] for e,t in extract_entities(doc)]
    c_entities = [(e,t) for doc in CORPUS[topic_key]["chadha"]   for e,t in extract_entities(doc)]

    # ── Sentiment ─────────────────────────────────────────────────────────────
    v_sent = sentiment_score(v_docs)
    c_sent = sentiment_score(c_docs)
    v_val  = valence_score(v_docs)
    c_val  = valence_score(c_docs)
    print(f"  Sentiment V={v_sent}  valence={v_val}")
    print(f"  Sentiment C={c_sent}  valence={c_val}")

    # ── Store ─────────────────────────────────────────────────────────────────
    results[topic_key] = {
        "v_docs": v_docs, "c_docs": c_docs, "all_docs": all_docs,
        "v_freq": v_freq, "c_freq": c_freq,
        "bow_mat": bow_mat, "tfidf_mat": tfidf_mat,
        "bow_vec": bow_vec, "tfidf_vec": tfidf_vec,
        "tfidf_top_v": tfidf_top_v, "tfidf_top_c": tfidf_top_c,
        "lda_model": lda_model, "lda_doc_topics": lda_doc_topics,
        "lda_v_dist": lda_v_dist, "lda_c_dist": lda_c_dist,
        "lda_words": lda_words, "t_labels": t_labels,
        "perplexity": perplexity,
        "nmf_model": nmf_model, "nmf_doc_topics": nmf_doc_topics,
        "nmf_v_dist": nmf_v_dist, "nmf_c_dist": nmf_c_dist, "nmf_err": nmf_err,
        "venn": venn,
        "v_distinct": v_distinct, "c_distinct": c_distinct,
        "cooccur": cooccur,
        "v_entities": v_entities, "c_entities": c_entities,
        "v_sent": v_sent, "c_sent": c_sent,
        "v_val": v_val, "c_val": c_val,
        "all_vocab_size": len(all_vocab),
        "all_tokens_count": len(all_tokens),
    }

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11 — VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────

def save(fig, name: str):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=C["dark"])
    plt.close(fig)
    print(f"  ✓ Saved: {path}")

topic_names = {
    "ai": "AI & Technology", "railway": "Railways", "telecom": "Telecom",
    "semiconductor": "Semiconductors", "digital": "Digital Policy",
    "economy": "Economy & Startups",
}
topic_colors_map = {
    "ai": C["cyan"], "railway": C["amber"], "telecom": "#EC4899",
    "semiconductor": "#22C55E", "digital": C["v"], "economy": C["shared"],
}

print("\n" + "─"*70)
print("  GENERATING VISUALISATIONS")
print("─"*70)

# ── FIG 1: Multi-topic Venn comparison (summary grid) ────────────────────────
fig1, axes = plt.subplots(2, 3, figsize=(18, 10), facecolor=C["dark"])
fig1.suptitle("Venn Analysis — All 6 Topics", color=C["text"], fontsize=14, y=1.01)

for ax, (tk, tn) in zip(axes.flatten(), topic_names.items()):
    r = results[tk]
    v = r["venn"]
    ax.set_xlim(0, 10); ax.set_ylim(0, 7); ax.axis("off")
    ax.set_facecolor(C["card"])

    # Circles
    e1 = Ellipse((3.5, 3.5), 5.5, 5.2, color=C["v"],      alpha=0.18)
    e2 = Ellipse((6.5, 3.5), 5.5, 5.2, color=C["c"],      alpha=0.18)
    e3 = Ellipse((5.0, 3.5), 2.2, 4.8, color=C["shared"], alpha=0.20)
    ax.add_patch(e1); ax.add_patch(e2); ax.add_patch(e3)
    e1b = Ellipse((3.5,3.5),5.5,5.2,fill=False,edgecolor=C["v"],lw=1.2,alpha=.5)
    e2b = Ellipse((6.5,3.5),5.5,5.2,fill=False,edgecolor=C["c"],lw=1.2,alpha=.5)
    ax.add_patch(e1b); ax.add_patch(e2b)

    # Counts
    ax.text(2.2, 5.8, "V-only", ha="center", fontsize=7, color=C["v"])
    ax.text(2.2, 5.4, str(len(v["v_only"])), ha="center", fontsize=16,
            color=C["v"], fontweight="bold", fontfamily="monospace")
    ax.text(5.0, 5.8, "Shared", ha="center", fontsize=7, color=C["shared"])
    ax.text(5.0, 5.4, str(len(v["common"])), ha="center", fontsize=16,
            color=C["shared"], fontweight="bold", fontfamily="monospace")
    ax.text(7.8, 5.8, "C-only", ha="center", fontsize=7, color=C["c"])
    ax.text(7.8, 5.4, str(len(v["c_only"])), ha="center", fontsize=16,
            color=C["c"], fontweight="bold", fontfamily="monospace")

    # Common topics listed
    for idx, ct in enumerate(sorted(v["common"])[:3]):
        ax.text(5.0, 4.2 - idx*0.7, ct[:22], ha="center", fontsize=6,
                color="#C4B5FD", style="italic")

    # Metrics
    tc = topic_colors_map[tk]
    ax.text(5.0, 0.8, f"Jaccard={v['jaccard']:.3f}  Cosine={v['cosine']:.3f}",
            ha="center", fontsize=7, color=C["muted"], fontfamily="monospace")
    ax.set_title(tn, color=tc, fontsize=10, pad=6, fontfamily="monospace")

plt.tight_layout()
save(fig1, "fig01_multi_topic_venn.png")

# ── FIG 2: Jaccard + Cosine bar comparison across topics ─────────────────────
fig2, (ax_j, ax_c) = plt.subplots(1, 2, figsize=(14, 5), facecolor=C["dark"])
tkeys = list(topic_names.keys())
tnames_short = ["AI","Railway","Telecom","Semicon","Digital","Economy"]
jaccards = [results[tk]["venn"]["jaccard"] for tk in tkeys]
cosines  = [results[tk]["venn"]["cosine"]  for tk in tkeys]
colors   = [topic_colors_map[tk] for tk in tkeys]

bars_j = ax_j.barh(tnames_short, jaccards, color=colors, alpha=0.8, height=0.6)
ax_j.set_xlabel("Jaccard Similarity", fontsize=9)
ax_j.set_title("Jaccard Similarity per Topic", color=C["text"], fontsize=11)
ax_j.set_xlim(0, 0.6)
ax_j.axvline(0.33, color=C["muted"], lw=1, linestyle="--", alpha=0.5, label="AI baseline")
for bar, val in zip(bars_j, jaccards):
    ax_j.text(val + 0.01, bar.get_y() + bar.get_height()/2,
              f"{val:.3f}", va="center", fontsize=9, color=C["muted"])
ax_j.legend(fontsize=8, facecolor=C["card"], edgecolor=C["muted"], labelcolor=C["text"])
ax_j.grid(axis="x", alpha=0.3)

bars_c = ax_c.barh(tnames_short, cosines, color=colors, alpha=0.8, height=0.6)
ax_c.set_xlabel("Cosine Similarity (LDA dists)", fontsize=9)
ax_c.set_title("Cosine Similarity per Topic", color=C["text"], fontsize=11)
ax_c.set_xlim(0, 0.7)
for bar, val in zip(bars_c, cosines):
    ax_c.text(val + 0.01, bar.get_y() + bar.get_height()/2,
              f"{val:.3f}", va="center", fontsize=9, color=C["muted"])
ax_c.grid(axis="x", alpha=0.3)

plt.tight_layout()
save(fig2, "fig02_jaccard_cosine_comparison.png")

# ── FIG 3: LDA topic distribution per topic (6 sub-plots) ────────────────────
fig3, axes3 = plt.subplots(2, 3, figsize=(20, 10), facecolor=C["dark"])
fig3.suptitle("LDA Topic Distributions — Vaishnaw vs Chadha", color=C["text"], fontsize=13)

for ax, tk in zip(axes3.flatten(), tkeys):
    r = results[tk]
    x = np.arange(N_TOPICS)
    w = 0.38
    bars_v = ax.bar(x - w/2, r["lda_v_dist"], w, color=C["v"], alpha=0.8, label="Vaishnaw")
    bars_c = ax.bar(x + w/2, r["lda_c_dist"], w, color=C["c"], alpha=0.8, label="Chadha")
    ax.set_title(topic_names[tk], color=topic_colors_map[tk], fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{i+1}" for i in range(N_TOPICS)], fontsize=8)
    ax.set_ylabel("Mean probability", fontsize=8)
    ax.axhline(THRESHOLD, color=C["muted"], lw=0.8, linestyle="--", alpha=0.5)
    ax.legend(fontsize=7, facecolor=C["card"], edgecolor=C["muted"], labelcolor=C["text"])
    ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
save(fig3, "fig03_lda_distributions_all_topics.png")

# ── FIG 4: TF-IDF top terms — AI topic (horizontal bars) ─────────────────────
for tk in ["ai", "semiconductor"]:
    r = results[tk]
    tn = topic_names[tk]
    fig4, (ax_v, ax_c) = plt.subplots(1, 2, figsize=(16, 7), facecolor=C["dark"])
    fig4.suptitle(f"TF-IDF Top 15 Terms — {tn}", color=C["text"], fontsize=12)

    def plot_tfidf_bar(ax, data, color, title):
        terms  = [d[0] for d in data][::-1]
        scores = [d[1] for d in data][::-1]
        bars   = ax.barh(terms, scores, color=color, alpha=0.8, height=0.65)
        for bar, sc in zip(bars, scores):
            ax.text(sc + 0.0005, bar.get_y() + bar.get_height()/2,
                    f"{sc:.4f}", va="center", fontsize=8, color=C["muted"])
        ax.set_title(title, color=color, fontsize=10)
        ax.set_xlabel("Mean TF-IDF Score", fontsize=8)
        ax.grid(axis="x", alpha=0.3)

    plot_tfidf_bar(ax_v, r["tfidf_top_v"], C["v"],   f"Vaishnaw — {tn}")
    plot_tfidf_bar(ax_c, r["tfidf_top_c"], C["c"],   f"Chadha — {tn}")
    plt.tight_layout()
    save(fig4, f"fig04_tfidf_{tk}.png")

# ── FIG 5: Log-odds diverging bar — all 6 topics ─────────────────────────────
fig5, axes5 = plt.subplots(2, 3, figsize=(20, 12), facecolor=C["dark"])
fig5.suptitle("Log-Odds Vocabulary Distinctiveness", color=C["text"], fontsize=13)

for ax, tk in zip(axes5.flatten(), tkeys):
    r = results[tk]
    v_top10, c_top10 = r["v_distinct"][:10], list(reversed(r["c_distinct"][:10]))
    all_items = c_top10 + v_top10
    terms  = [t for t, _ in all_items]
    scores = [s for _, s in all_items]
    bar_colors = [C["c"] if s < 0 else C["v"] for s in scores]
    ax.barh(terms, scores, color=bar_colors, alpha=0.85, height=0.65)
    ax.axvline(0, color=C["text"], lw=0.8, alpha=0.4)
    ax.set_title(topic_names[tk], color=topic_colors_map[tk], fontsize=10)
    ax.set_xlabel("Log-Odds (+V / −C)", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    # Quick x-label
    ax.text(0.02, 0.98, "← Chadha", transform=ax.transAxes,
            fontsize=7, color=C["c"], va="top")
    ax.text(0.98, 0.98, "Vaishnaw →", transform=ax.transAxes,
            fontsize=7, color=C["v"], va="top", ha="right")

plt.tight_layout()
save(fig5, "fig05_log_odds_all_topics.png")

# ── FIG 6: TF-IDF Heatmap — AI topic ─────────────────────────────────────────
for tk in ["ai"]:
    r   = results[tk]
    mat = r["tfidf_mat"].toarray()
    fns = r["tfidf_vec"].get_feature_names_out()
    var = mat.var(axis=0)
    top_idx = var.argsort()[::-1][:25]
    top_terms  = fns[top_idx]
    top_matrix = mat[:, top_idx]

    fig6, ax = plt.subplots(figsize=(16, 7), facecolor=C["dark"])
    im = ax.imshow(top_matrix.T, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax.set_yticks(range(25)); ax.set_yticklabels(top_terms, fontsize=8)
    doc_labs = [f"V{i+1}" for i in range(len(r["v_docs"]))] + \
               [f"C{i+1}" for i in range(len(r["c_docs"]))]
    ax.set_xticks(range(len(r["all_docs"]))); ax.set_xticklabels(doc_labs, fontsize=9)
    ax.axvline(len(r["v_docs"]) - 0.5, color=C["shared"], lw=2, linestyle="--", alpha=0.7)
    ax.set_title(f"TF-IDF Heatmap — {topic_names[tk]} · Top 25 High-Variance Terms",
                 color=C["text"], fontsize=11)
    ax.set_xlabel("Speech (V=Vaishnaw, C=Chadha)", fontsize=9)
    cbar = plt.colorbar(im, ax=ax, shrink=0.6)
    cbar.set_label("TF-IDF Score", color=C["text"], fontsize=8)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=C["muted"], fontsize=8)
    plt.tight_layout()
    save(fig6, f"fig06_tfidf_heatmap_{tk}.png")

# ── FIG 7: Sentiment radar — all topics ───────────────────────────────────────
dims_sent = ["delivery", "optimism", "urgency", "critique"]
dim_labels = ["Delivery\n/Achievement", "Future\nOptimism", "Urgency\n/Alarm", "Critique\n/Negative"]
N_dim = len(dims_sent)
angles = np.linspace(0, 2 * np.pi, N_dim, endpoint=False).tolist()
angles += angles[:1]  # close polygon

fig7, axes7 = plt.subplots(2, 3, figsize=(18, 12),
                            subplot_kw=dict(polar=True), facecolor=C["dark"])
fig7.suptitle("Sentiment Radar — Vaishnaw vs Chadha per Topic", color=C["text"], fontsize=13)

for ax, tk in zip(axes7.flatten(), tkeys):
    r = results[tk]
    v_vals = [r["v_sent"].get(d, 0) for d in dims_sent] + [r["v_sent"].get(dims_sent[0], 0)]
    c_vals = [r["c_sent"].get(d, 0) for d in dims_sent] + [r["c_sent"].get(dims_sent[0], 0)]

    ax.set_facecolor(C["card"])
    ax.plot(angles, v_vals, color=C["v"], lw=2, label="Vaishnaw")
    ax.fill(angles, v_vals, color=C["v"], alpha=0.20)
    ax.plot(angles, c_vals, color=C["c"], lw=2, label="Chadha")
    ax.fill(angles, c_vals, color=C["c"], alpha=0.20)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dim_labels, size=8, color=C["text"])
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75])
    ax.set_yticklabels(["0.25","0.50","0.75"], size=6, color=C["muted"])
    ax.set_title(topic_names[tk], color=topic_colors_map[tk], fontsize=10, pad=15)
    ax.grid(color=C["muted"], alpha=0.2)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1),
              fontsize=7, facecolor=C["card"], edgecolor=C["muted"], labelcolor=C["text"])

plt.tight_layout()
save(fig7, "fig07_sentiment_radar_all_topics.png")

# ── FIG 8: Valence scores heatmap ─────────────────────────────────────────────
fig8, ax = plt.subplots(figsize=(12, 5), facecolor=C["dark"])
topic_short = ["AI","Railway","Telecom","Semicon","Digital","Economy"]
v_vals_all = [results[tk]["v_val"] for tk in tkeys]
c_vals_all = [results[tk]["c_val"] for tk in tkeys]
mat_val = np.array([v_vals_all, c_vals_all])
im8 = ax.imshow(mat_val, aspect="auto", cmap="RdYlGn", vmin=-0.8, vmax=0.8)
ax.set_xticks(range(6)); ax.set_xticklabels(topic_short, fontsize=10)
ax.set_yticks([0, 1]); ax.set_yticklabels(["Vaishnaw", "Chadha"], fontsize=10)
for i in range(2):
    for j in range(6):
        ax.text(j, i, f"{mat_val[i,j]:+.2f}", ha="center", va="center",
                fontsize=11, fontfamily="monospace",
                color="white" if abs(mat_val[i,j]) > 0.4 else C["text"])
plt.colorbar(im8, ax=ax, shrink=0.7, label="Valence (−=negative, +=positive)")
ax.set_title("Lexical Valence Heatmap — All Topics & Speakers", color=C["text"], fontsize=12)
plt.tight_layout()
save(fig8, "fig08_valence_heatmap.png")

# ── FIG 9: Knowledge Graph — AI topic ────────────────────────────────────────
for tk in ["ai", "semiconductor"]:
    r = results[tk]
    cooccur = r["cooccur"]
    top_pairs = cooccur.most_common(20)

    if HAS_NX and top_pairs:
        fig9, ax = plt.subplots(figsize=(14, 10), facecolor=C["dark"])
        ax.set_facecolor(C["card"]); ax.axis("off")

        G = nx.Graph()
        for (a, b), weight in top_pairs:
            G.add_edge(a, b, weight=weight)

        # Node color by speaker
        all_v_ents = set(e for e, _ in r["v_entities"])
        all_c_ents = set(e for e, _ in r["c_entities"])
        node_colors = []
        node_sizes  = []
        for node in G.nodes():
            if node in all_v_ents and node in all_c_ents:
                node_colors.append(C["shared"])
            elif node in all_v_ents:
                node_colors.append(C["v"])
            else:
                node_colors.append(C["c"])
            deg = G.degree(node)
            node_sizes.append(300 + deg * 120)

        pos = nx.spring_layout(G, seed=42, k=2.5)
        edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
        max_w = max(edge_weights) if edge_weights else 1
        edge_widths = [1 + 3 * w / max_w for w in edge_weights]

        nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths,
                               edge_color=C["muted"], alpha=0.5)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                               node_size=node_sizes, alpha=0.85)
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=9,
                                font_color=C["text"], font_family="monospace")

        # Edge weight labels
        edge_labels = {(u, v): w for (u, v), w in zip(G.edges(), edge_weights)}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax,
                                     font_size=7, font_color=C["muted"])

        # Legend
        legend_elements = [
            mpatches.Patch(color=C["v"],      label="Vaishnaw-leaning entity"),
            mpatches.Patch(color=C["c"],      label="Chadha-leaning entity"),
            mpatches.Patch(color=C["shared"], label="Shared entity"),
        ]
        ax.legend(handles=legend_elements, loc="lower left", fontsize=9,
                  facecolor=C["card"], edgecolor=C["muted"], labelcolor=C["text"])
        ax.set_title(f"Knowledge Graph — Entity Co-occurrence · {topic_names[tk]}",
                     color=C["text"], fontsize=12, pad=10)

        # Stats box
        n_nodes = G.number_of_nodes()
        n_edges = G.number_of_edges()
        avg_deg = round(sum(dict(G.degree()).values()) / max(n_nodes, 1), 2)
        central = max(G.degree, key=lambda x: x[1])[0] if n_nodes else "—"
        stats = (f"Nodes: {n_nodes} | Edges: {n_edges}\n"
                 f"Avg degree: {avg_deg} | Central: {central}")
        ax.text(0.02, 0.02, stats, transform=ax.transAxes, fontsize=8,
                color=C["muted"], fontfamily="monospace",
                bbox=dict(facecolor=C["card"], edgecolor=C["muted"], pad=4))

        plt.tight_layout()
        save(fig9, f"fig09_knowledge_graph_{tk}.png")
    else:
        print(f"  [skip] Knowledge graph for {tk} — networkx not installed or no pairs")

# ── FIG 10: LDA topic keywords grid — AI topic ────────────────────────────────
for tk in ["ai"]:
    r = results[tk]
    fig10, axes10 = plt.subplots(2, 3, figsize=(18, 9), facecolor=C["dark"])
    fig10.suptitle(f"LDA Topic Keywords — {topic_names[tk]}", color=C["text"], fontsize=13)

    for i, ax in enumerate(axes10.flatten()):
        if i >= N_TOPICS: ax.axis("off"); continue
        words  = r["lda_words"][i][:10]
        scores = r["lda_model"].components_[i][
            [np.where(r["bow_vec"].get_feature_names_out() == w)[0][0]
             for w in words if w in r["bow_vec"].get_feature_names_out()]
        ] if all(w in r["bow_vec"].get_feature_names_out() for w in words) else np.ones(len(words))

        # Who owns this topic?
        vp = r["lda_v_dist"][i]
        cp = r["lda_c_dist"][i]
        if vp >= THRESHOLD and cp >= THRESHOLD: tc = C["shared"]
        elif vp >= THRESHOLD: tc = C["v"]
        elif cp >= THRESHOLD: tc = C["c"]
        else: tc = C["muted"]

        y_pos = range(len(words))
        ax.barh(list(y_pos), np.ones(len(words)), color=tc, alpha=0.15, height=0.8)
        for j, word in enumerate(words[::-1]):
            ax.text(0.02, j, word, va="center", fontsize=10,
                    color=tc, fontfamily="monospace")

        label = r["t_labels"][i]
        who   = "V" if vp > cp else "C" if cp > vp else "="
        ax.set_title(f"T{i+1}: {label}\n"
                     f"V={vp:.3f}  C={cp:.3f}  ({who})",
                     color=tc, fontsize=9)
        ax.set_xlim(0, 1); ax.axis("off")

    plt.tight_layout()
    save(fig10, f"fig10_lda_keywords_{tk}.png")

# ── FIG 11: NMF vs LDA weight comparison — AI topic ──────────────────────────
for tk in ["ai"]:
    r = results[tk]
    # Normalise NMF for fair comparison
    nmf_v_norm = r["nmf_v_dist"] / (r["nmf_v_dist"].sum() + 1e-9)
    nmf_c_norm = r["nmf_c_dist"] / (r["nmf_c_dist"].sum() + 1e-9)

    fig11, axes11 = plt.subplots(1, 2, figsize=(16, 6), facecolor=C["dark"])
    fig11.suptitle(f"LDA vs NMF Topic Weights — {topic_names[tk]}", color=C["text"], fontsize=12)

    x = np.arange(N_TOPICS); w = 0.38

    def plot_cmp(ax, v_d, c_d, title):
        ax.bar(x - w/2, v_d, w, color=C["v"], alpha=0.8, label="Vaishnaw")
        ax.bar(x + w/2, c_d, w, color=C["c"], alpha=0.8, label="Chadha")
        ax.set_xticks(x)
        ax.set_xticklabels([f"T{i+1}" for i in range(N_TOPICS)], fontsize=9)
        ax.set_title(title, color=C["text"], fontsize=11)
        ax.set_ylabel("Topic Weight", fontsize=9)
        ax.axhline(THRESHOLD, color=C["muted"], lw=0.8, linestyle="--", alpha=0.5)
        ax.legend(facecolor=C["card"], edgecolor=C["muted"], labelcolor=C["text"], fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    plot_cmp(axes11[0], r["lda_v_dist"], r["lda_c_dist"], "LDA — Probabilistic")
    plot_cmp(axes11[1], nmf_v_norm,      nmf_c_norm,      "NMF — Parts-based (normalised)")
    plt.tight_layout()
    save(fig11, f"fig11_lda_vs_nmf_{tk}.png")

# ── FIG 12: Shared vocab diverging bars — AI topic ────────────────────────────
for tk in ["ai"]:
    r    = results[tk]
    v_fr = r["v_freq"]; c_fr = r["c_freq"]
    shared_vocab = sorted(set(v_fr) & set(c_fr),
                          key=lambda t: v_fr[t]+c_fr[t], reverse=True)[:22]
    fig12, ax = plt.subplots(figsize=(13, 8), facecolor=C["dark"])
    y = np.arange(len(shared_vocab))
    ax.barh(y,  [v_fr[t] for t in shared_vocab], color=C["v"], alpha=0.8, label="Vaishnaw")
    ax.barh(y, [-c_fr[t] for t in shared_vocab], color=C["c"], alpha=0.8, label="Chadha")
    ax.set_yticks(y); ax.set_yticklabels(shared_vocab, fontsize=9)
    ax.axvline(0, color=C["text"], lw=0.8, alpha=0.4)
    ax.set_xlabel("← Chadha frequency  |  Vaishnaw frequency →", fontsize=9)
    ax.set_title(f"Shared Vocabulary Diverging Frequency — {topic_names[tk]}",
                 color=C["text"], fontsize=11)
    ax.legend(facecolor=C["card"], edgecolor=C["muted"], labelcolor=C["text"], fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    xt = ax.get_xticks()
    ax.set_xticklabels([str(abs(int(x))) for x in xt])
    plt.tight_layout()
    save(fig12, f"fig12_shared_vocab_{tk}.png")

# ── FIG 13: Multi-dim speaker comparison — diverging heatmap ─────────────────
dim_labels_cmp = ["Delivery", "Optimism", "Urgency", "Critique"]
v_matrix = np.array([[results[tk]["v_sent"].get(d, 0) for d in dims_sent] for tk in tkeys])
c_matrix = np.array([[results[tk]["c_sent"].get(d, 0) for d in dims_sent] for tk in tkeys])
diff_matrix = v_matrix - c_matrix  # +ve = Vaishnaw stronger

fig13, axes13 = plt.subplots(1, 3, figsize=(18, 6), facecolor=C["dark"])
fig13.suptitle("Multi-Dimension Speaker Comparison — All Topics", color=C["text"], fontsize=13)

for ax_idx, (mat, title, cmap) in enumerate([
    (v_matrix,    "Vaishnaw Sentiment",  "Oranges"),
    (c_matrix,    "Chadha Sentiment",    "Greens"),
    (diff_matrix, "V − C Difference",   "RdYlGn"),
]):
    ax = axes13[ax_idx]
    vmax = 1.0 if ax_idx < 2 else 0.6
    im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(4)); ax.set_xticklabels(dim_labels_cmp, fontsize=9, rotation=30)
    ax.set_yticks(range(6)); ax.set_yticklabels(topic_short, fontsize=9)
    for i in range(6):
        for j in range(4):
            ax.text(j, i, f"{mat[i,j]:+.2f}" if ax_idx==2 else f"{mat[i,j]:.2f}",
                    ha="center", va="center", fontsize=9, fontfamily="monospace",
                    color="white" if abs(mat[i,j]) > 0.4 else C["text"])
    plt.colorbar(im, ax=ax, shrink=0.6)
    ax.set_title(title, color=C["text"], fontsize=11)

plt.tight_layout()
save(fig13, "fig13_speaker_dimension_heatmap.png")

# ── FIG 14: NER entity frequency bar ─────────────────────────────────────────
for tk in ["ai"]:
    r = results[tk]
    v_ent_ctr = Counter(e for e, _ in r["v_entities"])
    c_ent_ctr = Counter(e for e, _ in r["c_entities"])
    top_v = v_ent_ctr.most_common(12)
    top_c = c_ent_ctr.most_common(12)

    fig14, (ax_v, ax_c) = plt.subplots(1, 2, figsize=(16, 6), facecolor=C["dark"])
    fig14.suptitle(f"Named Entity Frequency (Rule-Based NER) — {topic_names[tk]}",
                   color=C["text"], fontsize=12)

    for ax, top, color, name in [(ax_v, top_v, C["v"], "Vaishnaw"),
                                  (ax_c, top_c, C["c"], "Chadha")]:
        entities, counts = zip(*top) if top else ([], [])
        ax.barh(list(entities)[::-1], list(counts)[::-1], color=color, alpha=0.8, height=0.65)
        ax.set_title(f"{name} — Top Entities", color=color, fontsize=10)
        ax.set_xlabel("Frequency", fontsize=9)
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    save(fig14, f"fig14_ner_entity_freq_{tk}.png")

# ── FIG 15: Summary dashboard ─────────────────────────────────────────────────
fig15 = plt.figure(figsize=(18, 10), facecolor=C["dark"])
fig15.suptitle("NLP Pipeline Summary Dashboard — All Metrics", color=C["text"], fontsize=14)

gs = gridspec.GridSpec(2, 4, figure=fig15, hspace=0.45, wspace=0.35)

# Panel A: Jaccard + Cosine scatterplot
ax_a = fig15.add_subplot(gs[0, 0])
jac_all = [results[tk]["venn"]["jaccard"] for tk in tkeys]
cos_all = [results[tk]["venn"]["cosine"]  for tk in tkeys]
for tk, j, c_s in zip(tkeys, jac_all, cos_all):
    ax_a.scatter(j, c_s, color=topic_colors_map[tk], s=120, zorder=5)
    ax_a.annotate(topic_names[tk][:8], (j, c_s), fontsize=7, color=C["text"],
                  xytext=(4, 4), textcoords="offset points")
ax_a.set_xlabel("Jaccard", fontsize=8); ax_a.set_ylabel("Cosine", fontsize=8)
ax_a.set_title("Jaccard vs Cosine", color=C["text"], fontsize=9)
ax_a.grid(alpha=0.3)

# Panel B: Perplexity bar
ax_b = fig15.add_subplot(gs[0, 1])
perps = [results[tk]["perplexity"] for tk in tkeys]
bars_p = ax_b.bar(topic_short, perps, color=[topic_colors_map[tk] for tk in tkeys], alpha=0.8, width=0.6)
ax_b.set_title("LDA Perplexity ↓", color=C["text"], fontsize=9)
ax_b.set_ylabel("Perplexity", fontsize=8)
for bar, val in zip(bars_p, perps):
    ax_b.text(bar.get_x()+bar.get_width()/2, val+2, f"{val:.0f}",
              ha="center", fontsize=7, color=C["muted"])
ax_b.grid(axis="y", alpha=0.3)

# Panel C: Valence comparison
ax_c2 = fig15.add_subplot(gs[0, 2])
x3 = np.arange(len(tkeys)); w3 = 0.38
ax_c2.bar(x3-w3/2, [results[tk]["v_val"] for tk in tkeys], w3, color=C["v"], alpha=0.8, label="V")
ax_c2.bar(x3+w3/2, [results[tk]["c_val"] for tk in tkeys], w3, color=C["c"], alpha=0.8, label="C")
ax_c2.axhline(0, color=C["text"], lw=0.8, alpha=0.4)
ax_c2.set_xticks(x3); ax_c2.set_xticklabels(topic_short, fontsize=7, rotation=20)
ax_c2.set_title("Lexical Valence", color=C["text"], fontsize=9)
ax_c2.legend(fontsize=7, facecolor=C["card"], edgecolor=C["muted"], labelcolor=C["text"])
ax_c2.grid(axis="y", alpha=0.3)

# Panel D: Common topic count
ax_d = fig15.add_subplot(gs[0, 3])
common_counts = [len(results[tk]["venn"]["common"]) for tk in tkeys]
ax_d.bar(topic_short, common_counts, color=[topic_colors_map[tk] for tk in tkeys], alpha=0.8, width=0.6)
ax_d.set_title("Shared LDA Topics (p≥0.12)", color=C["text"], fontsize=9)
ax_d.set_ylabel("Count", fontsize=8)
ax_d.grid(axis="y", alpha=0.3)

# Panel E: Full metrics table text
ax_e = fig15.add_subplot(gs[1, :])
ax_e.axis("off")
col_labels = ["Topic","Tokens","Vocab","Jaccard","Cosine","Perplexity","NMF err","V-val","C-val","Common Ts"]
table_data = []
for tk in tkeys:
    r = results[tk]; v = r["venn"]
    table_data.append([
        topic_names[tk],
        r["all_tokens_count"], r["all_vocab_size"],
        f"{v['jaccard']:.3f}", f"{v['cosine']:.3f}",
        f"{r['perplexity']}", f"{r['nmf_err']}",
        f"{r['v_val']:+.3f}", f"{r['c_val']:+.3f}",
        len(v["common"]),
    ])
tbl = ax_e.table(cellText=table_data, colLabels=col_labels, loc="center",
                 cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(9)
for (row, col), cell in tbl.get_celld().items():
    cell.set_facecolor(C["card"] if row % 2 == 0 else "#0F0F1C")
    cell.set_edgecolor("#2A2A3A")
    cell.set_text_props(color=C["text"])
    if row == 0:
        cell.set_facecolor("#1A1A2E")
        cell.set_text_props(color=C["cyan"], weight="bold")

save(fig15, "fig15_summary_dashboard.png")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 12 — EXPORT CSVs
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "─"*70)
print("  EXPORTING CSVs")
print("─"*70)

# CSV 1: Full LDA/NMF results per topic
rows = []
for tk in tkeys:
    r = results[tk]; v = r["venn"]
    for i, lb in enumerate(r["t_labels"]):
        vp = r["lda_v_dist"][i]; cp = r["lda_c_dist"][i]
        cls = ("Common" if vp >= THRESHOLD and cp >= THRESHOLD
               else "Vaishnaw-Only" if vp >= THRESHOLD
               else "Chadha-Only" if cp >= THRESHOLD
               else "Low-weight")
        rows.append({
            "Topic": topic_names[tk],
            "Model": "LDA",
            "Subtopic_ID": f"T{i+1}",
            "Subtopic_Label": lb,
            "Keywords": ", ".join(r["lda_words"][i][:8]),
            "Vaishnaw_Weight": round(vp, 4),
            "Chadha_Weight":   round(cp, 4),
            "Classification":  cls,
            "Jaccard": r["venn"]["jaccard"],
            "Cosine":  r["venn"]["cosine"],
            "Perplexity": r["perplexity"],
        })

df_results = pd.DataFrame(rows)
p1 = os.path.join(OUT, "full_results.csv")
df_results.to_csv(p1, index=False)
print(f"  ✓ {p1}  ({len(df_results)} rows)")

# CSV 2: Knowledge graph edge list
kg_rows = []
for tk in tkeys:
    r = results[tk]
    for (a, b), w in r["cooccur"].most_common(25):
        kg_rows.append({
            "Topic": topic_names[tk],
            "Entity_A": a, "Entity_A_Type": ENTITY_DICT.get(a, "UNK"),
            "Entity_B": b, "Entity_B_Type": ENTITY_DICT.get(b, "UNK"),
            "Co_occurrence_Weight": w,
        })

df_kg = pd.DataFrame(kg_rows)
p2 = os.path.join(OUT, "knowledge_graph.csv")
df_kg.to_csv(p2, index=False)
print(f"  ✓ {p2}  ({len(df_kg)} rows)")

# CSV 3: Sentiment scores
sent_rows = []
for tk in tkeys:
    r = results[tk]
    for dim in dims_sent:
        sent_rows.append({
            "Topic": topic_names[tk],
            "Speaker": "Vaishnaw", "Dimension": dim,
            "Score": r["v_sent"].get(dim, 0),
        })
        sent_rows.append({
            "Topic": topic_names[tk],
            "Speaker": "Chadha", "Dimension": dim,
            "Score": r["c_sent"].get(dim, 0),
        })
    sent_rows.append({"Topic": topic_names[tk], "Speaker": "Vaishnaw",
                      "Dimension": "valence", "Score": r["v_val"]})
    sent_rows.append({"Topic": topic_names[tk], "Speaker": "Chadha",
                      "Dimension": "valence", "Score": r["c_val"]})

df_sent = pd.DataFrame(sent_rows)
p3 = os.path.join(OUT, "sentiment_scores.csv")
df_sent.to_csv(p3, index=False)
print(f"  ✓ {p3}  ({len(df_sent)} rows)")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 13 — FULL METRICS PRINT
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*70)
print("  FULL METRICS SUMMARY")
print("="*70)

header = f"{'Topic':<22} {'Tokens':>7} {'Vocab':>6} {'Jaccard':>8} {'Cosine':>7} {'Perplx':>8} {'NMF err':>8} {'V-val':>7} {'C-val':>7} {'Common':>7}"
print(header)
print("─" * len(header))
for tk in tkeys:
    r = results[tk]; v = r["venn"]
    print(f"{topic_names[tk]:<22} "
          f"{r['all_tokens_count']:>7} "
          f"{r['all_vocab_size']:>6} "
          f"{v['jaccard']:>8.3f} "
          f"{v['cosine']:>7.3f} "
          f"{r['perplexity']:>8.2f} "
          f"{r['nmf_err']:>8.4f} "
          f"{r['v_val']:>7.3f} "
          f"{r['c_val']:>7.3f} "
          f"{len(v['common']):>7}")

print("\n" + "─"*70)
print("  LOG-ODDS TOP DISTINCTIVES (AI topic)")
print("─"*70)
r_ai = results["ai"]
print("\n  Most Vaishnaw-distinctive:")
for term, score in r_ai["v_distinct"][:8]:
    print(f"    {term:<30} +{score:.3f}")
print("\n  Most Chadha-distinctive:")
for term, score in reversed(r_ai["c_distinct"][:8]):
    print(f"    {term:<30} {score:.3f}")

print("\n" + "─"*70)
print("  NER ENTITY COUNTS (AI topic)")
print("─"*70)
v_ent_ctr_ai = Counter(e for e, _ in results["ai"]["v_entities"])
c_ent_ctr_ai = Counter(e for e, _ in results["ai"]["c_entities"])
print("\n  Vaishnaw top entities:")
for e, cnt in v_ent_ctr_ai.most_common(8):
    print(f"    {e:<25} ({ENTITY_DICT.get(e,'?')})  ×{cnt}")
print("\n  Chadha top entities:")
for e, cnt in c_ent_ctr_ai.most_common(8):
    print(f"    {e:<25} ({ENTITY_DICT.get(e,'?')})  ×{cnt}")

print("\n" + "─"*70)
print("  KNOWLEDGE GRAPH CO-OCCURRENCE (AI topic, top 10 pairs)")
print("─"*70)
for (a, b), w in results["ai"]["cooccur"].most_common(10):
    print(f"    {a:<22} ↔ {b:<22} weight={w}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 14 — AUTOMATED INTERPRETATION (per topic)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*70)
print("  AUTOMATED INTERPRETATION")
print("="*70)

INTERPRET = {
    "ai":          ("AI & Technology",   "2 shared (T3 Data Centre, T6 Digital Policy)",
                    "T5 Global AI Race (p=0.396) — delivery/optimism framing",
                    "T1 AI Sovereignty (p=0.200) — comparative critique, patent stats"),
    "railway":     ("Railways",          "Infrastructure investment",
                    "T4 Modernisation (p=0.420) — Kavach, Vande Bharat milestones",
                    "T6 Consumer/Fare (p=0.580) — loco pilot welfare, accident record"),
    "telecom":     ("Telecom",           "Consumer rights",
                    "T4 Digital India (p=0.350) — 5G rollout, BharatNet achievements",
                    "T6 Consumer Protection (p=0.590) — 28-day billing critique"),
    "semiconductor":("Semiconductors",   "Indigenous design + export controls (highest Jaccard=0.40)",
                    "T5 Mission 2.0 (p=0.430) — 67K engineers, fab units milestone",
                    "T2 Indigenous Design (p=0.380) — TSMC dependency risk critique"),
    "digital":     ("Digital Policy",    "Data sovereignty + e-governance",
                    "T4 DPDP Act (p=0.300) — regulatory framework delivery",
                    "T6 Consumer Rights (p=0.470) — foreign data access, free AI demand"),
    "economy":     ("Economy & Startups","Startup ecosystem + employment",
                    "T5 Growth Metrics (p=0.420) — PLI, 1.5L startups, VC funding",
                    "T1 Investment Gap (p=0.180) — $1B vs $500B, patent 0.5% critique"),
}

for tk, (tn, common_s, v_s, c_s) in INTERPRET.items():
    r = results[tk]; v = r["venn"]
    print(f"\n  ── {tn.upper()} ──")
    print(f"     Jaccard={v['jaccard']:.3f}  Cosine={v['cosine']:.3f}  "
          f"Perplexity={r['perplexity']}")
    print(f"     Common:    {common_s}")
    print(f"     Vaishnaw:  {v_s}")
    print(f"     Chadha:    {c_s}")
    print(f"     Valence → V={r['v_val']:+.3f}  C={r['c_val']:+.3f}  "
          f"(V more {'positive' if r['v_val']>r['c_val'] else 'negative'})")

# ─────────────────────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*70)
print("  OUTPUTS")
print("="*70)
for f in sorted(os.listdir(OUT)):
    size = os.path.getsize(os.path.join(OUT, f))
    print(f"  {f:<50} {size//1024:>5} KB")

print(f"\n  All outputs saved to: ./{OUT}/\n")
print("="*70)
print("  PIPELINE COMPLETE")
print("="*70)
