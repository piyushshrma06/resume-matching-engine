import math

# =========================
# SKILL ALIASES
# =========================

SKILL_ALIASES = {
    # Languages
    "python": "python",
    "pyhton": "python",
    "java": "java",
    "javascript": "javascript",
    "javascrpit": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "typescrpit": "typescript",
    "c++": "cpp",
    "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",

    # ML / Data
    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",
    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",
    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics",
    "stats": "statistics",
    "regression": "regression",
    "clustering": "clustering",
    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",
    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",
    "pandas": "pandas",
    "numpy": "numpy",

    # Frontend
    "react": "react",
    "reacts": "react",
    "reactjs": "react",
    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",
    "redux": "redux",
    "tailwind": "tailwind",
    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",
    "jest": "jest",
    "graphql": "graphql",

    # Backend
    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot",
    "springboot": "spring_boot",
    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",
    "microservices": "microservices",

    # Databases
    "sql": "sql",
    "mysql": "mysql",
    "mysq": "mysql",
    "postgresql": "postgresql",
    "postgres": "postgresql",
    "mongodb": "mongodb",
    "redis": "redis",

    # DevOps
    "docker": "docker",
    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s": "kubernetes",
    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",
    "aws": "aws",

    # Mobile
    "android": "android",
    "firebase": "firebase",

    # CS Fundamentals
    "algorithms": "algorithms",
    "algoritms": "algorithms",
    "data structure": "data_structures",
    "data structures": "data_structures",
    "competitive programming": "competitive_programming",

    # Design
    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",
    "figma": "figma",
}


# =========================
# RESUME DATA
# =========================

RESUMES = [
    {
        "name": "Arjun Sharma",
        "skills": "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"
    },
    {
        "name": "Priya Nair",
        "skills": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"
    },
    {
        "name": "Rahul Gupta",
        "skills": "Java, Spring Boot, MySql, Microservices, Docker, kubernates"
    },
    {
        "name": "Sneha Patel",
        "skills": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"
    },
    {
        "name": "Vikram Singh",
        "skills": "C++, Algoritms, Data Structure, competitive programming, python"
    },
    {
        "name": "Ananya Krishnan",
        "skills": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"
    },
    {
        "name": "Karan Mehta",
        "skills": "Python, Sklearn, XGboost, feature engineering, SQL, tableau"
    },
    {
        "name": "Deepika Rao",
        "skills": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"
    },
    {
        "name": "Aditya Kumar",
        "skills": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"
    },
    {
        "name": "Meera Iyer",
        "skills": "python, R, statistics, ML, regression, clustering, Power-BI"
    }
]


# =========================
# JOB DESCRIPTIONS
# =========================

JOB_DESCRIPTIONS = [
    {
        "id": "JD-1",
        "company": "Kakao",
        "role": "ML Engineer",
        "required": "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization",
        "preferred": "NLP, BERT, Feature Engineering, Statistics"
    },
    {
        "id": "JD-2",
        "company": "Naver",
        "role": "Backend Engineer",
        "required": "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes",
        "preferred": "REST API, CI/CD, Redis"
    },
    {
        "id": "JD-3",
        "company": "Line",
        "role": "Frontend Engineer",
        "required": "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS",
        "preferred": "Node.js, GraphQL, Redux, Jest, AWS"
    }
]


# =========================
# NORMALIZATION
# =========================

def normalize_skills(raw_skills):
    tokens = [token.strip().lower() for token in raw_skills.split(",")]

    normalized = []
    seen = set()

    for token in tokens:
        if token in SKILL_ALIASES:
            canonical = SKILL_ALIASES[token]

            if canonical not in seen:
                normalized.append(canonical)
                seen.add(canonical)

    return normalized


# =========================
# VOCABULARY
# =========================

def build_vocabulary(resumes):
    vocab = set()

    for resume in resumes:
        vocab.update(resume["normalized_skills"])

    return sorted(vocab)


# =========================
# DOCUMENT FREQUENCY
# =========================

def compute_document_frequency(resumes, vocabulary):
    df = {}

    for skill in vocabulary:
        count = 0

        for resume in resumes:
            if skill in resume["normalized_skills"]:
                count += 1

        df[skill] = count

    return df


# =========================
# TF-IDF
# =========================

def compute_tfidf(resumes, vocabulary, df):
    tfidf_vectors = []

    for resume in resumes:
        vector = []

        total_skills = len(resume["normalized_skills"])

        for skill in vocabulary:
            if skill in resume["normalized_skills"]:
                tf = 1 / total_skills
                idf = math.log(10 / df[skill])
                tfidf = tf * idf
            else:
                tfidf = 0

            vector.append(tfidf)

        tfidf_vectors.append(vector)

    return tfidf_vectors


# =========================
# JD BINARY VECTORS
# =========================

def build_jd_vectors(job_descriptions, vocabulary):
    jd_vectors = []

    for jd in job_descriptions:
        all_skills = normalize_skills(
            jd["required"] + "," + jd["preferred"]
        )

        vector = []

        for skill in vocabulary:
            vector.append(1 if skill in all_skills else 0)

        jd_vectors.append(vector)

    return jd_vectors


# =========================
# COSINE SIMILARITY
# =========================

def cosine_similarity(a, b):
    dot_product = sum(x * y for x, y in zip(a, b))

    magnitude_a = math.sqrt(sum(x ** 2 for x in a))
    magnitude_b = math.sqrt(sum(x ** 2 for x in b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0

    return dot_product / (magnitude_a * magnitude_b)


# =========================
# RANKING
# =========================

def rank_candidates(resumes, tfidf_vectors, jd_vectors):
    results = []

    for jd_index, jd in enumerate(JOB_DESCRIPTIONS):
        scores = []

        for resume_index, resume in enumerate(resumes):
            similarity = cosine_similarity(
                tfidf_vectors[resume_index],
                jd_vectors[jd_index]
            )

            scores.append(
                (
                    resume["name"],
                    round(similarity, 2)
                )
            )

        scores.sort(key=lambda x: (-x[1], x[0]))

        results.append(
            (
                jd,
                scores[:3]
            )
        )

    return results


# =========================
# MAIN
# =========================

def main():
    for resume in RESUMES:
        resume["normalized_skills"] = normalize_skills(
            resume["skills"]
        )

    vocabulary = build_vocabulary(RESUMES)

    df = compute_document_frequency(
        RESUMES,
        vocabulary
    )

    tfidf_vectors = compute_tfidf(
        RESUMES,
        vocabulary,
        df
    )

    jd_vectors = build_jd_vectors(
        JOB_DESCRIPTIONS,
        vocabulary
    )

    rankings = rank_candidates(
        RESUMES,
        tfidf_vectors,
        jd_vectors
    )

    for jd, top_candidates in rankings:
        print(
            f"{jd['id']} — {jd['company']} ({jd['role']})"
        )

        formatted = []

        for name, score in top_candidates:
            formatted.append(f"{name}({score:.2f})")

        print(", ".join(formatted))
        print()


if __name__ == "__main__":
    main()