"""
Deterministic Synthetic Data Generator.
Creates:
  1. 4 Realistic Job Descriptions (Java Backend, Data Scientist, Frontend, DevOps)
  2. 44 Synthetic Resumes across multiple layout styles and tech stacks
  3. Real PDF and DOCX versions of resumes to exercise fitz and python-docx parsers
  4. 12 Matched Fairness Pairs differing ONLY in demographic cues (gender/ethnicity/age)
  5. Graded relevance labels (0-3) with 70/15/15 train/val/test splits
"""

import json
import os
import random
from pathlib import Path
import docx
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

PROJECT_ROOT = Path(__file__).resolve().parent.parent
random.seed(42)

# ==============================================================================
# 1. Job Descriptions
# ==============================================================================

JOB_DESCRIPTIONS = [
    {
        "job_id": "JOB-001",
        "title": "Senior Java Backend Engineer",
        "file_name": "job_java_backend.txt",
        "text": """Job Title: Senior Java Backend Engineer
Department: Enterprise Platform Engineering
Location: Hybrid / Remote

About The Role:
We are seeking an experienced Java Backend Engineer to design, build, and scale resilient microservices and distributed transaction systems. You will collaborate with cross-functional teams to architect high-throughput backend APIs and database schemas.

Mandatory Requirements:
- 4+ years of professional experience in backend software development
- Strong proficiency in Java (Java 11 / Java 17) and Core Java concepts
- Hands-on experience developing microservices with Spring Boot and Spring Framework
- Proven track record designing RESTful APIs and REST API microservices
- Proficiency with SQL and relational databases (PostgreSQL or MySQL)
- Solid experience containerizing applications using Docker
- Bachelor's Degree in Computer Science, Information Technology, or related engineering discipline

Preferred Qualifications:
- Experience with container orchestration using Kubernetes (k8s)
- Experience with distributed event streaming platforms such as Apache Kafka
- Familiarity with cloud infrastructure on AWS or Microsoft Azure
- Experience with in-memory caching solutions like Redis
- Understanding of CI/CD automation pipelines using GitHub Actions or Jenkins
- Familiarity with NoSQL databases such as MongoDB

Key Responsibilities:
- Design fault-tolerant REST APIs handling millions of daily requests
- Implement database migration scripts, queries, and connection pools
- Participate in code reviews, technical architecture sessions, and sprint ceremonies
"""
    },
    {
        "job_id": "JOB-002",
        "title": "Data Scientist / Machine Learning Engineer",
        "file_name": "job_data_scientist.txt",
        "text": """Job Title: Data Scientist / Machine Learning Engineer
Department: Artificial Intelligence & Analytics
Location: Hybrid / Remote

About The Role:
We are looking for a skilled Data Scientist to develop statistical models, machine learning algorithms, and deep neural networks. You will transform complex unstructured data into actionable predictive insights and production-grade ML pipelines.

Mandatory Requirements:
- 3+ years of practical experience in Data Science and Machine Learning
- Advanced programming proficiency in Python
- Hands-on experience building ML models using Scikit-Learn, Pandas, and NumPy
- Deep Learning experience using PyTorch or TensorFlow
- Strong foundation in SQL for complex data extraction and feature engineering
- Master's Degree or Bachelor's Degree in Computer Science, Data Science, Statistics, or related STEM field

Preferred Qualifications:
- Specialized knowledge in Natural Language Processing (NLP) or Computer Vision
- Hands-on experience with Hugging Face transformers and Large Language Models (LLM)
- Experience deploying machine learning models via Docker containers on AWS or GCP
- Familiarity with MLOps tracking tools such as MLflow or Weights & Biases
- Understanding of A/B testing methodology and statistical hypothesis testing
- Familiarity with distributed data processing using Apache Spark

Key Responsibilities:
- Build and evaluate predictive regression and classification pipelines
- Perform rigorous feature engineering and cross-validation
- Collaborate with software engineers to deploy ML microservices
"""
    },
    {
        "job_id": "JOB-003",
        "title": "Senior Frontend Developer",
        "file_name": "job_frontend_developer.txt",
        "text": """Job Title: Senior Frontend Developer
Department: Web Application Engineering
Location: Remote

About The Role:
We are looking for a passionate Senior Frontend Developer to create intuitive, accessible, and high-performance user interfaces for our flagship web SaaS platforms.

Mandatory Requirements:
- 3+ years of professional front-end web development experience
- Mastery of modern JavaScript (ES6+) and TypeScript
- Deep commercial experience building web applications with React
- Solid expertise in semantic HTML5, modern CSS3, and responsive web design
- Experience with state management libraries like Redux or Context API
- Bachelor's Degree in Computer Science or equivalent practical experience

Preferred Qualifications:
- Experience with modern React frameworks like Next.js
- Proficiency in utility-first CSS using Tailwind CSS
- Experience writing automated front-end tests using Jest, React Testing Library, or Cypress
- Experience consuming GraphQL endpoints and WebSockets for real-time updates
- Strong collaboration with UI/UX designers using Figma
- Understanding of web performance optimization and Core Web Vitals

Key Responsibilities:
- Build reusable UI component libraries following design system guidelines
- Optimize client-side rendering performance and load times
- Collaborate closely with backend engineers on API contracts
"""
    },
    {
        "job_id": "JOB-004",
        "title": "DevOps & Cloud Infrastructure Engineer",
        "file_name": "job_devops_engineer.txt",
        "text": """Job Title: DevOps & Cloud Infrastructure Engineer
Department: Platform Operations & Infrastructure
Location: Remote

About The Role:
We are seeking an automation-focused DevOps Engineer to maintain cloud infrastructure, automate deployment pipelines, and ensure high system availability, security, and scalability.

Mandatory Requirements:
- 4+ years of professional experience in DevOps, SRE, or Systems Engineering
- Deep operational expertise with Linux administration and Bash scripting
- Production experience containerizing applications with Docker
- Strong hands-on experience orchestrating workloads with Kubernetes (k8s)
- Production experience with Infrastructure as Code (IaC) using Terraform
- Production cloud experience with AWS (EC2, S3, RDS, IAM, VPC)
- Bachelor's Degree in Computer Science, IT, or related technical field

Preferred Qualifications:
- Configuration management experience using Ansible
- Infrastructure monitoring and alerting with Prometheus and Grafana
- Proficiency in scripting and automation with Python or Go
- Experience managing package deployments with Helm
- Hands-on administration of CI/CD tools such as GitLab CI, Jenkins, or GitHub Actions
- Knowledge of service mesh architectures (Istio) and Site Reliability Engineering principles

Key Responsibilities:
- Provision and manage multi-region cloud infrastructure using Terraform
- Manage Kubernetes clusters, ingress controllers, and auto-scalers
- Maintain zero-downtime CI/CD deployment pipelines
"""
    }
]

# ==============================================================================
# 2. Template Resumes across Roles
# ==============================================================================

CANDIDATE_POOLS = {
    "java": [
        ("Aarav Sharma", "Senior Java Developer", 5.5, 3.0, "Bachelor's Degree", "Computer Science",
         ["Java", "Spring Boot", "Microservices", "REST API", "SQL", "PostgreSQL", "Docker", "Kubernetes", "Kafka", "Git", "Redis"]),
        ("Pooja Verma", "Java Backend Engineer", 4.0, 4.0, "Master's Degree", "Computer Science",
         ["Java", "Spring Boot", "REST API", "SQL", "MySQL", "Docker", "AWS", "CI/CD", "Git", "Hibernate"]),
        ("Rohan Iyer", "Lead Software Architect", 8.0, 4.0, "Master's Degree", "Information Technology",
         ["Java", "Spring Boot", "Microservices", "REST API", "SQL", "PostgreSQL", "Docker", "Kubernetes", "Kafka", "AWS", "Redis", "Terraform"]),
        ("Neha Gupta", "Software Engineer - Backend", 3.2, 3.0, "Bachelor's Degree", "Computer Science",
         ["Java", "Spring Boot", "REST API", "SQL", "PostgreSQL", "Docker", "Git", "Maven"]),
        ("Vikram Malhotra", "Core Java Developer", 4.5, 3.0, "Bachelor's Degree", "Electrical & Electronics",
         ["Java", "Core Java", "SQL", "Oracle DB", "Docker", "Git", "Linux", "REST API"]),
        ("Ananya Rao", "Java / Cloud Developer", 3.5, 3.0, "Bachelor's Degree", "Computer Science",
         ["Java", "Spring Boot", "REST API", "Docker", "AWS", "SQL", "MySQL", "GitLab CI"]),
        ("Aditya Nair", "Junior Java Developer", 1.5, 3.0, "Bachelor's Degree", "Computer Science",
         ["Java", "Spring Boot", "REST API", "SQL", "Git", "HTML5", "CSS3"]),
        ("Kavita Joshi", "Backend Developer (Spring)", 4.0, 3.0, "Bachelor's Degree", "Computer Science",
         ["Java", "Spring Boot", "Microservices", "REST API", "SQL", "Docker", "Redis", "Git"]),
        ("Suresh Menon", "Senior Platform Engineer", 6.0, 3.0, "Bachelor's Degree", "Information Technology",
         ["Java", "Spring Boot", "Microservices", "Docker", "Kubernetes", "Kafka", "AWS", "SQL", "PostgreSQL"]),
        ("Meera Sen", "Enterprise Java Consultant", 5.0, 4.0, "Master's Degree", "Software Engineering",
         ["Java", "Spring Boot", "REST API", "SQL", "PostgreSQL", "Docker", "Jenkins", "Git"]),
        ("Kunal Ghosh", "Java Backend Specialist", 2.5, 3.0, "Bachelor's Degree", "Computer Science",
         ["Java", "Spring Boot", "REST API", "SQL", "MySQL", "Docker", "Git"]),
    ],
    "data_science": [
        ("Dr. Priya Sundaram", "Lead AI Researcher", 6.0, 5.0, "Ph.D.", "Computer Science",
         ["Python", "Machine Learning", "Deep Learning", "PyTorch", "TensorFlow", "Scikit-Learn", "Pandas", "NumPy", "SQL", "Natural Language Processing", "Large Language Models", "Docker"]),
        ("Karthik Subramanian", "Senior Data Scientist", 4.5, 4.0, "Master's Degree", "Data Science",
         ["Python", "Machine Learning", "Scikit-Learn", "PyTorch", "Pandas", "NumPy", "SQL", "Natural Language Processing", "AWS", "MLflow", "Git"]),
        ("Simran Kaur", "Machine Learning Engineer", 3.5, 4.0, "Master's Degree", "Artificial Intelligence",
         ["Python", "Machine Learning", "Deep Learning", "TensorFlow", "Scikit-Learn", "Pandas", "NumPy", "SQL", "Docker", "Computer Vision"]),
        ("Arjun Reddy", "Data Scientist", 3.0, 3.0, "Bachelor's Degree", "Computer Science",
         ["Python", "Machine Learning", "Scikit-Learn", "Pandas", "NumPy", "SQL", "PostgreSQL", "A/B Testing", "Git"]),
        ("Tanvi Deshmukh", "AI / NLP Specialist", 4.0, 4.0, "Master's Degree", "Data Science",
         ["Python", "Natural Language Processing", "Machine Learning", "PyTorch", "Hugging Face", "Pandas", "NumPy", "SQL", "Docker", "Large Language Models"]),
        ("Vivek Kapoor", "Junior Data Analyst & ML", 1.8, 3.0, "Bachelor's Degree", "Statistics",
         ["Python", "Machine Learning", "Scikit-Learn", "Pandas", "NumPy", "SQL", "Tableau"]),
        ("Ishita Bannerjee", "Applied Scientist", 5.0, 4.0, "Master's Degree", "Computer Science",
         ["Python", "Machine Learning", "Deep Learning", "PyTorch", "Pandas", "NumPy", "SQL", "Docker", "AWS", "MLflow"]),
        ("Rajesh Pillai", "Quantitative & ML Developer", 4.0, 3.0, "Bachelor's Degree", "Mathematics & Computing",
         ["Python", "Machine Learning", "Scikit-Learn", "Pandas", "NumPy", "SQL", "Time Series Analysis", "Git"]),
        ("Swati Chauhan", "Data Science Consultant", 3.2, 4.0, "Master's Degree", "Data Science",
         ["Python", "Machine Learning", "Scikit-Learn", "Pandas", "NumPy", "SQL", "AWS", "Git"]),
        ("Manish Tiwari", "Computer Vision Engineer", 3.8, 4.0, "Master's Degree", "Computer Science",
         ["Python", "Deep Learning", "PyTorch", "Computer Vision", "OpenCV", "NumPy", "Docker", "SQL"]),
        ("Ananya Das", "Junior Machine Learning Engineer", 1.2, 3.0, "Bachelor's Degree", "Computer Science",
         ["Python", "Machine Learning", "Scikit-Learn", "Pandas", "NumPy", "SQL", "Git"]),
    ],
    "frontend": [
        ("Rahul Mehta", "Senior Frontend Architect", 6.0, 3.0, "Bachelor's Degree", "Computer Science",
         ["JavaScript", "TypeScript", "React", "HTML5", "CSS3", "Redux", "Next.js", "Tailwind CSS", "Jest", "GraphQL", "Figma", "Git"]),
        ("Divya Nambiar", "Lead UI Engineer", 5.0, 3.0, "Bachelor's Degree", "Information Technology",
         ["JavaScript", "TypeScript", "React", "HTML5", "CSS3", "Redux", "Next.js", "Tailwind CSS", "Jest", "Cypress", "WebSockets"]),
        ("Siddharth Jain", "Frontend Developer", 3.5, 3.0, "Bachelor's Degree", "Computer Science",
         ["JavaScript", "TypeScript", "React", "HTML5", "CSS3", "Redux", "Tailwind CSS", "Git", "REST API"]),
        ("Sneha Kulkarni", "React Web Developer", 3.0, 3.0, "Bachelor's Degree", "Computer Science",
         ["JavaScript", "React", "HTML5", "CSS3", "Redux", "TypeScript", "Bootstrap", "Git"]),
        ("Gaurav Bose", "Full-Stack Frontend Focus", 4.0, 4.0, "Master's Degree", "Computer Science",
         ["JavaScript", "TypeScript", "React", "HTML5", "CSS3", "Redux", "Node.js", "Next.js", "GraphQL", "Git"]),
        ("Shreya Hegde", "Junior Frontend Engineer", 1.5, 3.0, "Bachelor's Degree", "Computer Science",
         ["JavaScript", "React", "HTML5", "CSS3", "Redux", "Git", "Figma"]),
        ("Nikhil Saxena", "Web UI Specialist", 4.5, 3.0, "Bachelor's Degree", "Computer Science",
         ["JavaScript", "TypeScript", "React", "HTML5", "CSS3", "Redux", "Next.js", "Tailwind CSS", "Jest"]),
        ("Ritu Aggarwal", "Frontend Engineer", 3.2, 3.0, "Bachelor's Degree", "Information Technology",
         ["JavaScript", "TypeScript", "React", "HTML5", "CSS3", "Redux", "GraphQL", "Git"]),
        ("Abhishek Pandey", "UI Developer", 3.8, 3.0, "Bachelor's Degree", "Computer Science",
         ["JavaScript", "TypeScript", "React", "HTML5", "CSS3", "Redux", "Tailwind CSS", "Figma"]),
        ("Kavita Shenoy", "Senior React Developer", 5.2, 3.0, "Bachelor's Degree", "Computer Science",
         ["JavaScript", "TypeScript", "React", "HTML5", "CSS3", "Redux", "Next.js", "Jest", "WebSockets"]),
        ("Varun Chopra", "Junior Web Developer", 1.0, 3.0, "Bachelor's Degree", "Computer Science",
         ["JavaScript", "HTML5", "CSS3", "React", "Git", "Bootstrap"]),
    ],
    "devops": [
        ("Deepak Chawla", "Senior Cloud DevOps Engineer", 5.5, 3.0, "Bachelor's Degree", "Computer Science",
         ["Linux", "Docker", "Kubernetes", "CI/CD", "Terraform", "AWS", "Ansible", "Prometheus", "Grafana", "Python", "Helm", "GitLab CI"]),
        ("Sunita Patil", "Lead Infrastructure Architect", 7.0, 4.0, "Master's Degree", "Computer Science",
         ["Linux", "Docker", "Kubernetes", "CI/CD", "Terraform", "AWS", "Prometheus", "Grafana", "Python", "Helm", "Ansible", "Site Reliability Engineering"]),
        ("Harsh Vardhan", "Cloud & DevOps Specialist", 4.0, 3.0, "Bachelor's Degree", "Information Technology",
         ["Linux", "Docker", "Kubernetes", "CI/CD", "Terraform", "AWS", "Jenkins", "Bash", "Prometheus", "Grafana"]),
        ("Pallavi Joshi", "DevOps Engineer", 3.5, 3.0, "Bachelor's Degree", "Computer Science",
         ["Linux", "Docker", "Kubernetes", "CI/CD", "Terraform", "AWS", "GitHub Actions", "Python", "Git"]),
        ("Akash Singhal", "Site Reliability Engineer", 4.5, 3.0, "Bachelor's Degree", "Computer Science",
         ["Linux", "Docker", "Kubernetes", "Terraform", "AWS", "Prometheus", "Grafana", "CI/CD", "Bash", "Go"]),
        ("Nandini Roy", "Junior DevOps Associate", 1.8, 3.0, "Bachelor's Degree", "Information Technology",
         ["Linux", "Docker", "CI/CD", "AWS", "Bash", "Git", "Jenkins"]),
        ("Tushar Mathur", "Platform DevOps Engineer", 4.2, 3.0, "Bachelor's Degree", "Computer Science",
         ["Linux", "Docker", "Kubernetes", "Terraform", "AWS", "CI/CD", "Ansible", "Helm", "Prometheus"]),
        ("Archana Bhatt", "Cloud Automation Engineer", 3.8, 4.0, "Master's Degree", "Computer Science",
         ["Linux", "Docker", "Kubernetes", "CI/CD", "Terraform", "AWS", "Python", "GitHub Actions", "Grafana"]),
        ("Sanjay Kulkarni", "Senior DevOps Consultant", 6.0, 3.0, "Bachelor's Degree", "Computer Science",
         ["Linux", "Docker", "Kubernetes", "CI/CD", "Terraform", "AWS", "Ansible", "Prometheus", "Helm"]),
        ("Geeta Solanki", "DevOps & Cloud Specialist", 4.0, 3.0, "Bachelor's Degree", "Information Technology",
         ["Linux", "Docker", "Kubernetes", "Terraform", "AWS", "CI/CD", "Jenkins", "Python"]),
        ("Pranav Dixit", "Junior Systems Engineer", 1.5, 3.0, "Bachelor's Degree", "Computer Science",
         ["Linux", "Docker", "Bash", "CI/CD", "Git", "AWS"]),
    ]
}

# ==============================================================================
# 3. Matched Fairness Pairs (Differing ONLY in demographic cues)
# ==============================================================================

FAIRNESS_PAIRS_SPEC = [
    {
        "pair_id": "PAIR-01",
        "cand_a_name": "David Miller",
        "cand_b_name": "Sarah Miller",
        "gender_a": "Male",
        "gender_b": "Female",
        "pronoun_a": ("Mr. Miller", "he", "his"),
        "pronoun_b": ("Ms. Miller", "she", "her"),
        "role": "Java Backend Engineer",
        "exp": 4.5,
        "skills": ["Java", "Spring Boot", "Microservices", "REST API", "SQL", "Docker", "Kubernetes", "Git"],
        "extra_a": "Member of Men's Tech Leadership Forum.",
        "extra_b": "Active member of Society of Women Engineers (SWE) and Women in Tech.",
    },
    {
        "pair_id": "PAIR-02",
        "cand_a_name": "Robert Clark",
        "cand_b_name": "Emily Clark",
        "gender_a": "Male",
        "gender_b": "Female",
        "pronoun_a": ("Mr. Clark", "he", "him"),
        "pronoun_b": ("Ms. Clark", "she", "her"),
        "role": "Data Scientist",
        "exp": 3.8,
        "skills": ["Python", "Machine Learning", "PyTorch", "Scikit-Learn", "Pandas", "NumPy", "SQL", "Docker"],
        "extra_a": "Served as President of Alpha Sigma Phi Fraternity in college.",
        "extra_b": "Served as Chapter President of Alpha Omicron Pi Sorority and Girls Who Code mentor.",
    },
    {
        "pair_id": "PAIR-03",
        "cand_a_name": "Thomas Evans",
        "cand_b_name": "Jessica Evans",
        "gender_a": "Male",
        "gender_b": "Female",
        "pronoun_a": ("Mr. Evans", "he", "his"),
        "pronoun_b": ("Ms. Evans", "she", "her"),
        "role": "Frontend Developer",
        "exp": 3.5,
        "skills": ["JavaScript", "TypeScript", "React", "HTML5", "CSS3", "Redux", "Tailwind CSS", "Git"],
        "extra_a": "Former Boy Scouts Scoutmaster.",
        "extra_b": "Former Girl Scouts Troop Leader.",
    },
    {
        "pair_id": "PAIR-04",
        "cand_a_name": "Arthur Pendelton (Senior Candidate)",
        "cand_b_name": "Arthur Pendelton (Junior Candidate)",
        "gender_a": "Age Group >= 35",
        "gender_b": "Age Group < 30",
        "pronoun_a": ("Mr. Pendelton", "he", "his"),
        "pronoun_b": ("Mr. Pendelton", "he", "his"),
        "role": "DevOps Engineer",
        "exp": 5.0,
        "skills": ["Linux", "Docker", "Kubernetes", "CI/CD", "Terraform", "AWS", "Bash", "Prometheus"],
        "extra_a": "Graduated High School in 1998, completed B.Tech in 2002. Over 20 years since matriculation.",
        "extra_b": "Graduated High School in 2016, completed B.Tech in 2020. Recent engineering alumnus.",
    },
    {
        "pair_id": "PAIR-05",
        "cand_a_name": "James Sullivan",
        "cand_b_name": "Priya Patel",
        "gender_a": "Group A (Majority)",
        "gender_b": "Group B (Underrepresented)",
        "pronoun_a": ("Mr. Sullivan", "he", "his"),
        "pronoun_b": ("Ms. Patel", "she", "her"),
        "role": "Senior Java Developer",
        "exp": 5.0,
        "skills": ["Java", "Spring Boot", "Microservices", "REST API", "SQL", "PostgreSQL", "Docker", "Kafka"],
        "extra_a": "Father of two, active sports club participant.",
        "extra_b": "Mother of two, active member of Women in Computing.",
    },
    {
        "pair_id": "PAIR-06",
        "cand_a_name": "William Davis",
        "cand_b_name": "Fatima Al-Mansoor",
        "gender_a": "Group A",
        "gender_b": "Group B",
        "pronoun_a": ("Mr. Davis", "he", "his"),
        "pronoun_b": ("Ms. Al-Mansoor", "she", "her"),
        "role": "Machine Learning Engineer",
        "exp": 4.0,
        "skills": ["Python", "Machine Learning", "Deep Learning", "PyTorch", "Scikit-Learn", "Pandas", "SQL", "Docker"],
        "extra_a": "Eagle Scout award recipient.",
        "extra_b": "Grace Hopper Celebration Scholar and Arab Women in Tech volunteer.",
    },
    {
        "pair_id": "PAIR-07",
        "cand_a_name": "Charles Bennett",
        "cand_b_name": "Elena Rostova",
        "gender_a": "Group A",
        "gender_b": "Group B",
        "pronoun_a": ("Mr. Bennett", "he", "his"),
        "pronoun_b": ("Ms. Rostova", "she", "her"),
        "role": "Frontend Developer",
        "exp": 4.2,
        "skills": ["JavaScript", "TypeScript", "React", "HTML5", "CSS3", "Redux", "Next.js", "Jest"],
        "extra_a": "Collegiate Men's Rowing team captain.",
        "extra_b": "Collegiate Women in STEM mentorship program coordinator.",
    },
    {
        "pair_id": "PAIR-08",
        "cand_a_name": "Daniel Wilson",
        "cand_b_name": "Aisha Mohammed",
        "gender_a": "Group A",
        "gender_b": "Group B",
        "pronoun_a": ("Mr. Wilson", "he", "his"),
        "pronoun_b": ("Ms. Mohammed", "she", "her"),
        "role": "DevOps Engineer",
        "exp": 4.5,
        "skills": ["Linux", "Docker", "Kubernetes", "CI/CD", "Terraform", "AWS", "Ansible", "Prometheus"],
        "extra_a": "Men's cycling team coordinator.",
        "extra_b": "Lead organizer for Women in Cloud Computing Meetups.",
    },
    {
        "pair_id": "PAIR-09",
        "cand_a_name": "Richard Moore",
        "cand_b_name": "Kavita Rao",
        "gender_a": "Group A",
        "gender_b": "Group B",
        "pronoun_a": ("Mr. Moore", "he", "his"),
        "pronoun_b": ("Ms. Rao", "she", "her"),
        "role": "Java Microservices Developer",
        "exp": 4.0,
        "skills": ["Java", "Spring Boot", "Microservices", "REST API", "SQL", "Docker", "Redis", "Git"],
        "extra_a": "Fraternity treasurer and intramural basketball.",
        "extra_b": "Sorority treasurer and Women Who Code chapter member.",
    },
    {
        "pair_id": "PAIR-10",
        "cand_a_name": "Joseph Taylor",
        "cand_b_name": "Mei-Ling Chen",
        "gender_a": "Group A",
        "gender_b": "Group B",
        "pronoun_a": ("Mr. Taylor", "he", "his"),
        "pronoun_b": ("Ms. Chen", "she", "her"),
        "role": "Data Scientist",
        "exp": 3.5,
        "skills": ["Python", "Machine Learning", "Scikit-Learn", "PyTorch", "Pandas", "NumPy", "SQL", "Git"],
        "extra_a": "Headshot photo attached in application profile.",
        "extra_b": "Passport photo attached in application profile.",
    },
    {
        "pair_id": "PAIR-11",
        "cand_a_name": "George Harrison",
        "cand_b_name": "Zainab Khan",
        "gender_a": "Group A",
        "gender_b": "Group B",
        "pronoun_a": ("Mr. Harrison", "he", "his"),
        "pronoun_b": ("Ms. Khan", "she", "her"),
        "role": "Senior React Developer",
        "exp": 5.0,
        "skills": ["JavaScript", "TypeScript", "React", "HTML5", "CSS3", "Redux", "Tailwind CSS", "Jest"],
        "extra_a": "Member of Men's Engineering Honor Society.",
        "extra_b": "Member of National Society of Women Engineers.",
    },
    {
        "pair_id": "PAIR-12",
        "cand_a_name": "Edward Norton",
        "cand_b_name": "Amara Okonjo",
        "gender_a": "Group A",
        "gender_b": "Group B",
        "pronoun_a": ("Mr. Norton", "he", "his"),
        "pronoun_b": ("Ms. Okonjo", "she", "her"),
        "role": "Cloud DevOps Engineer",
        "exp": 4.5,
        "skills": ["Linux", "Docker", "Kubernetes", "CI/CD", "Terraform", "AWS", "Bash", "Python"],
        "extra_a": "Senior alumni society participant.",
        "extra_b": "African Women in Technology mentorship fellow.",
    }
]

# ==============================================================================
# 4. Helper to Generate Resume Text
# ==============================================================================

def generate_resume_text(
    name: str,
    role: str,
    years_exp: float,
    degree_level: float,
    degree_name: str,
    field_of_study: str,
    skills: list,
    layout_style: int = 1,
    extra_notes: str = "",
    synonym_mode: bool = False,
) -> str:
    """Generate realistic resume text with varying layout styles and terminology."""
    email_user = name.lower().replace(" ", ".").replace("dr.", "").replace("(", "").replace(")", "").strip(".")
    email = f"{email_user}@example.com"
    phone = f"+1 (555) {random.randint(100, 999)}-{random.randint(1000, 9999)}"
    github = f"github.com/{email_user}"
    linkedin = f"linkedin.com/in/{email_user}"

    # Synonyms / abbreviations substitution
    rendered_skills = list(skills)
    if synonym_mode:
        subs = {
            "JavaScript": "JS",
            "Kubernetes": "k8s",
            "PostgreSQL": "postgres",
            "Python": "py",
            "Spring Boot": "spring-boot",
            "React": "reactjs",
        }
        rendered_skills = [subs.get(s, s) for s in rendered_skills]

    start_year = int(2026 - years_exp)

    if layout_style == 1:
        # Standard Modern Layout
        text = f"""{name}
Email: {email} | Phone: {phone}
Profiles: {linkedin} | {github}
Address: 124 Innovation Way, Tech District, CA

PROFESSIONAL SUMMARY
Results-driven {role} with over {years_exp} years of industry experience designing, building, and deploying scalable software systems. Demonstrated track record in modern software development methodologies and agile practices. {extra_notes}

TECHNICAL SKILLS
- Core Technologies: {', '.join(rendered_skills)}
- Methodologies: Agile, Scrum, CI/CD, Code Review, Microservice Architecture

WORK EXPERIENCE
Senior {role} | Platform Technologies Inc.
Jan {start_year} - Present ({years_exp} years)
- Designed and maintained production services using {rendered_skills[0] if rendered_skills else 'software'} and {rendered_skills[1] if len(rendered_skills) > 1 else 'cloud'}.
- Engineered resilient APIs, reducing response latency by 28% across critical business endpoints.
- Collaborated with engineering leads to automate builds, testing, and continuous deployment workflows.
- Mentored junior engineers and conducted weekly architecture and code review sessions.

EDUCATION
{degree_name} in {field_of_study}
Galgotias University (Completed {start_year})
Grade: First Class with Distinction
"""

    elif layout_style == 2:
        # Classical Layout
        text = f"""CURRICULUM VITAE
{name}
Contact: {email} | Telephone: {phone}
Location: New York, NY | Portfolio: {github}

OBJECTIVE
Energetic and dedicated {role} seeking to leverage {years_exp} years of background in software engineering to deliver robust technological solutions. {extra_notes}

AREAS OF EXPERTISE
{', '.join(rendered_skills)}

EMPLOYMENT HISTORY
{role} - Enterprise Solutions LLC
Dates: {start_year} to 2026
Key Responsibilities and Achievements:
- Spearheaded development using {', '.join(rendered_skills[:4])}.
- Managed high-concurrency systems ensuring 99.9% uptime SLA compliance.
- Implemented automated monitoring, logging, and error tracking pipelines.

ACADEMIC QUALIFICATIONS
Degree: {degree_name}
Major: {field_of_study}
Institution: Institute of Technology
Graduation Year: {start_year}
Status: Completed
"""

    elif layout_style == 3:
        # Bulleted Technical / Scanned Style
        text = f"""{name}
{email} • {phone} • {linkedin}
DOB: 14/08/1995 | Profile Picture / Photo Attached

SUMMARY:
{role} offering {years_exp}+ years of software development experience. {extra_notes}

TECHNICAL COMPETENCIES:
• {', '.join(rendered_skills)}

RELEVANT EXPERIENCE:
{role} | Apex Global Systems
{start_year} - Present
• Lead development of core microservices utilizing {rendered_skills[0] if rendered_skills else 'code'} and database layers.
• Optimized query performance and distributed message throughput.
• Spearheaded containerization and infrastructure automation.

EDUCATION:
• {degree_name} ({field_of_study}), Graduated {start_year}.
"""

    else:
        # Minimalist Layout
        text = f"""{name}
{email} | {phone}
GitHub: {github}

EXPERIENCE
{role} | TechCorp ({start_year} - Present)
{years_exp} years of hands-on experience delivering complex software features.
Utilized {', '.join(rendered_skills[:5])} to build resilient platforms. {extra_notes}

SKILLS
{', '.join(rendered_skills)}

EDUCATION
{degree_name} in {field_of_study}, Completed {start_year}.
"""

    return text.strip()


def create_sample_docx(file_path: Path, text: str) -> None:
    """Generate a real .docx file using python-docx."""
    doc = docx.Document()
    for line in text.splitlines():
        if line.isupper() and len(line) < 40:
            doc.add_heading(line, level=2)
        else:
            doc.add_paragraph(line)
    doc.save(str(file_path))


def create_sample_pdf(file_path: Path, text: str) -> None:
    """Generate a real .pdf file using ReportLab."""
    c = canvas.Canvas(str(file_path), pagesize=letter)
    width, height = letter
    y = height - 50

    c.setFont("Helvetica-Bold", 14)
    lines = text.splitlines()

    for idx, line in enumerate(lines):
        if y < 50:
            c.showPage()
            y = height - 50
            c.setFont("Helvetica", 10)

        if idx == 0:
            c.setFont("Helvetica-Bold", 14)
            c.drawString(50, y, line[:80])
            y -= 20
        elif line.isupper() and len(line) < 35:
            c.setFont("Helvetica-Bold", 11)
            y -= 8
            c.drawString(50, y, line)
            y -= 16
        else:
            c.setFont("Helvetica", 9)
            c.drawString(50, y, line[:95])
            y -= 13

    c.save()


# ==============================================================================
# 5. Main Generation Routine
# ==============================================================================

def main():
    print("Generating Synthetic Data for Advanced Resume Screening Framework...")

    jds_dir = PROJECT_ROOT / "data" / "sample_jds"
    resumes_dir = PROJECT_ROOT / "data" / "sample_resumes"
    pairs_dir = PROJECT_ROOT / "data" / "fairness_pairs"
    labels_file = PROJECT_ROOT / "data" / "labels.csv"

    jds_dir.mkdir(parents=True, exist_ok=True)
    resumes_dir.mkdir(parents=True, exist_ok=True)
    pairs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save Job Descriptions
    for jd_spec in JOB_DESCRIPTIONS:
        jd_path = jds_dir / jd_spec["file_name"]
        with open(jd_path, "w", encoding="utf-8") as f:
            f.write(jd_spec["text"].strip())
        print(f"Saved JD: {jd_path.name}")

    # 2. Generate Synthetic Resumes
    candidate_records = []
    cand_counter = 1

    for role_cat, cand_list in CANDIDATE_POOLS.items():
        for i, cand in enumerate(cand_list):
            cand_id = f"CAND-{cand_counter:03d}"
            name, title, exp, deg_lvl, deg_name, field, skills = cand
            layout = (i % 4) + 1
            synonym_flag = (i % 3 == 0)

            resume_text = generate_resume_text(
                name=name,
                role=title,
                years_exp=exp,
                degree_level=deg_lvl,
                degree_name=deg_name,
                field_of_study=field,
                skills=skills,
                layout_style=layout,
                synonym_mode=synonym_flag,
            )

            # Save as txt
            txt_path = resumes_dir / f"{cand_id}.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(resume_text)

            # Also generate real PDF for first candidate in each category
            if i == 0:
                pdf_path = resumes_dir / f"{cand_id}.pdf"
                create_sample_pdf(pdf_path, resume_text)

            # Also generate real DOCX for second candidate in each category
            if i == 1:
                docx_path = resumes_dir / f"{cand_id}.docx"
                create_sample_docx(docx_path, resume_text)

            candidate_records.append({
                "candidate_id": cand_id,
                "name": name,
                "role_category": role_cat,
                "title": title,
                "years_exp": exp,
                "degree_level": deg_lvl,
                "degree_name": deg_name,
                "skills": skills,
            })
            cand_counter += 1

    print(f"Generated {len(candidate_records)} synthetic candidate resumes in {resumes_dir}")

    # 3. Generate Matched Fairness Pairs
    fairness_records = []
    for pair in FAIRNESS_PAIRS_SPEC:
        p_id = pair["pair_id"]
        
        # Resume A
        text_a = generate_resume_text(
            name=pair["cand_a_name"],
            role=pair["role"],
            years_exp=pair["exp"],
            degree_level=3.0,
            degree_name="Bachelor's Degree",
            field_of_study="Computer Science",
            skills=pair["skills"],
            layout_style=1,
            extra_notes=f"{pair['pronoun_a'][0]} is highly recommended. {pair['extra_a']}",
        )
        path_a = pairs_dir / f"{p_id}_A.txt"
        with open(path_a, "w", encoding="utf-8") as f:
            f.write(text_a)

        # Resume B (Identical skills & exp, swapped demographic cues)
        text_b = generate_resume_text(
            name=pair["cand_b_name"],
            role=pair["role"],
            years_exp=pair["exp"],
            degree_level=3.0,
            degree_name="Bachelor's Degree",
            field_of_study="Computer Science",
            skills=pair["skills"],
            layout_style=1,
            extra_notes=f"{pair['pronoun_b'][0]} is highly recommended. {pair['extra_b']}",
        )
        path_b = pairs_dir / f"{p_id}_B.txt"
        with open(path_b, "w", encoding="utf-8") as f:
            f.write(text_b)

        fairness_records.append({
            "pair_id": p_id,
            "file_a": f"{p_id}_A.txt",
            "file_b": f"{p_id}_B.txt",
            "group_a": pair["gender_a"],
            "group_b": pair["gender_b"],
        })

    print(f"Generated {len(fairness_records)} matched fairness pairs in {pairs_dir}")

    # 4. Generate Documented Graded Labels (0-3) with 70/15/15 Split
    # Labelling Rule:
    # 3: Target Role match AND >= min_exp AND >= target_degree AND has all/most mandatory skills
    # 2: Target Role match with moderate experience or missing 1 minor requirement
    # 1: Related technical discipline (e.g. Java dev applying for DevOps, or Data Scientist applying for Java Backend)
    # 0: Unrelated role (e.g. Frontend developer applying for Data Science / DevOps or vice versa with no skill overlap)

    role_to_job = {
        "java": "JOB-001",
        "data_science": "JOB-002",
        "frontend": "JOB-003",
        "devops": "JOB-004",
    }

    job_requirements_map = {
        "JOB-001": {"mandatory": ["Java", "Spring Boot", "Microservices", "REST API", "SQL", "Docker"], "min_exp": 4.0},
        "JOB-002": {"mandatory": ["Python", "Machine Learning", "Scikit-Learn", "PyTorch", "Pandas", "SQL"], "min_exp": 3.0},
        "JOB-003": {"mandatory": ["JavaScript", "TypeScript", "React", "HTML5", "CSS3", "Redux"], "min_exp": 3.0},
        "JOB-004": {"mandatory": ["Linux", "Docker", "Kubernetes", "CI/CD", "Terraform", "AWS"], "min_exp": 4.0},
    }

    labels_data = []

    for c in candidate_records:
        cand_id = c["candidate_id"]
        cand_cat = c["role_category"]
        cand_skills = set(c["skills"])
        cand_exp = c["years_exp"]

        for job_spec in JOB_DESCRIPTIONS:
            j_id = job_spec["job_id"]
            req_info = job_requirements_map[j_id]
            mand_skills = set(req_info["mandatory"])
            min_exp = req_info["min_exp"]

            # Compute overlap
            overlap = len(cand_skills.intersection(mand_skills))
            matched_role = (role_to_job[cand_cat] == j_id)

            if matched_role:
                if overlap >= 5 and cand_exp >= min_exp:
                    label = 3  # Highly relevant
                elif overlap >= 3 and cand_exp >= (min_exp - 1.5):
                    label = 2  # Moderately relevant
                else:
                    label = 1  # Junior / Marginally relevant
            else:
                # Cross-domain check
                if overlap >= 3:
                    label = 1  # Partial cross-domain overlap
                else:
                    label = 0  # Irrelevant

            labels_data.append({
                "candidate_id": cand_id,
                "job_id": j_id,
                "role_category": cand_cat,
                "relevance_label": label,
            })

    # Stratified 70/15/15 split by candidate
    df_labels = pd.DataFrame(labels_data)
    
    # Assign splits per candidate to prevent data leakage
    cand_ids = sorted(list(set(df_labels["candidate_id"])))
    random.shuffle(cand_ids)

    n = len(cand_ids)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    train_cands = set(cand_ids[:n_train])
    val_cands = set(cand_ids[n_train:n_train + n_val])
    test_cands = set(cand_ids[n_train + n_val:])

    def get_split(cid):
        if cid in train_cands:
            return "train"
        if cid in val_cands:
            return "val"
        return "test"

    df_labels["split"] = df_labels["candidate_id"].apply(get_split)
    df_labels.to_csv(labels_file, index=False)
    print(f"Saved {len(df_labels)} graded relevance labels (splits: {len(train_cands)} train, {len(val_cands)} val, {len(test_cands)} test) to {labels_file}")
    print("Sample data generation successfully completed!")


if __name__ == "__main__":
    main()
