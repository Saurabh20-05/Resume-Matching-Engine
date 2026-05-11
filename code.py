import math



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

    # Web — Frontend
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

    # Web — Backend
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

    # DevOps / Cloud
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





resumes_raw = {
    "Arjun Sharma": "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning",
    "Priya Nair": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS",
    "Rahul Gupta": "Java, Spring Boot, MySql, Microservices, Docker, kubernates",
    "Sneha Patel": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib",
    "Vikram Singh": "C++, Algoritms, Data Structure, competitive programming, python",
    "Ananya Krishnan": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD",
    "Karan Mehta": "Python, Sklearn, XGboost, feature engineering, SQL, tableau",
    "Deepika Rao": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma",
    "Aditya Kumar": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest",
    "Meera Iyer": "python, R, statistics, ML, regression, clustering, Power-BI"
}



jds_raw = {

    "JD-1 — Kakao (ML Engineer)": "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization, NLP, BERT, Feature Engineering, Statistics",
    
    "JD-2 — Naver (Backend Engineer)": "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes, REST API, CI/CD, Redis",
    
    "JD-3 — Line (Frontend Engineer)": "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS, Node.js, GraphQL, Redux, Jest, AWS"
}




def normalize(text):

    tokens = [t.strip().lower() for t in text.split(',')]

    clean_skills = []

    for t in tokens:

        if t in SKILL_ALIASES:
        
            clean_skills.append(SKILL_ALIASES[t])
  
    return sorted(list(set(clean_skills))) # Deduplicated

resumes_cleaned = {name: normalize(skills) for name, skills in resumes_raw.items()}



vocab = set()

for skills in resumes_cleaned.values():

    vocab.update(skills)

vocab = sorted(list(vocab))



df = {skill: sum(1 for s in resumes_cleaned.values() if skill in s) for skill in vocab}

idf = {skill: math.log(10 / df[skill]) for skill in vocab}

resume_vectors = {}

for name, skills in resumes_cleaned.items():

    vec = []

    n = len(skills)

    for skill in vocab:

        if skill in skills:

            tf = 1 / n

            vec.append(tf * idf[skill])

        else:

            vec.append(0.0)

    resume_vectors[name] = vec



def get_jd_vector(text):

    skills = normalize(text)

    return [1 if skill in skills else 0 for skill in vocab]


def cosine_similarity(v1, v2):

    dot_product = sum(a * b for a, b in zip(v1, v2))

    mag1 = math.sqrt(sum(a * a for a in v1))

    mag2 = math.sqrt(sum(b * b for b in v2))

    return dot_product / (mag1 * mag2) if mag1 and mag2 else 0.0



for jd_title, jd_text in jds_raw.items():

    jd_vec = get_jd_vector(jd_text)

    scores = []

    for name, r_vec in resume_vectors.items():

        score = cosine_similarity(r_vec, jd_vec)

        scores.append((name, score))
    

    scores.sort(key=lambda x: (-x[1], x[0]))
    
    top_3 = [f"{name}({round(score, 2)})" for name, score in scores[:3]]

    print(f"{jd_title}\n{', '.join(top_3)}\n")