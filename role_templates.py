"""
role_templates.py
====================
Beginner note:
This module provides ready-made Job Description templates for common
roles, so a recruiter doesn't have to type a full JD from scratch every
time — they can pick a template, then edit the details (years of
experience, specific tech stack, etc.) to fit their actual opening.

This is a simple Python dictionary, not a database — beginner-friendly
and easy to extend. To add your own template, just add a new entry
following the same pattern.
"""

from typing import Dict


ROLE_TEMPLATES: Dict[str, str] = {
    "Software Engineer (Backend)": """
We are hiring a Backend Software Engineer.

Required Skills: Python, SQL, REST API design, Git, Docker, 2+ years of professional experience.
Preferred Skills: AWS or GCP, Kubernetes, Redis, CI/CD pipelines.
Education: Bachelor's degree in Computer Science or equivalent practical experience.

Responsibilities:
- Design, build, and maintain backend services and APIs.
- Write clean, tested, well-documented code.
- Collaborate with frontend and product teams to ship features.
- Participate in code reviews and on-call rotations.
""".strip(),

    "Software Engineer (Frontend)": """
We are hiring a Frontend Software Engineer.

Required Skills: JavaScript, React, HTML, CSS, Git, 2+ years of professional experience.
Preferred Skills: TypeScript, Next.js, Tailwind CSS, testing frameworks (Jest, Cypress).
Education: Bachelor's degree in Computer Science or equivalent practical experience.

Responsibilities:
- Build responsive, accessible user interfaces.
- Collaborate with designers to implement pixel-accurate UI.
- Optimize application performance and loading speed.
- Write unit and integration tests.
""".strip(),

    "Data Scientist": """
We are hiring a Data Scientist.

Required Skills: Python, SQL, Pandas, Scikit-learn, statistics, 2+ years of experience.
Preferred Skills: PyTorch or TensorFlow, cloud ML platforms (SageMaker, Vertex AI), A/B testing experience.
Education: Bachelor's or Master's degree in a quantitative field (CS, Statistics, Math, etc.).

Responsibilities:
- Analyze large datasets to extract actionable business insights.
- Build and evaluate predictive models.
- Communicate findings clearly to non-technical stakeholders.
- Collaborate with engineering to deploy models to production.
""".strip(),

    "Machine Learning Engineer": """
We are hiring a Machine Learning Engineer.

Required Skills: Python, PyTorch or TensorFlow, MLOps fundamentals, 2+ years of experience.
Preferred Skills: Docker, Kubernetes, model serving (ONNX, TorchServe), distributed training.
Education: Bachelor's or Master's degree in Computer Science, Machine Learning, or related field.

Responsibilities:
- Design, train, and deploy machine learning models to production.
- Build data pipelines for training and evaluation.
- Monitor model performance and retrain as needed.
- Collaborate with data scientists and backend engineers.
""".strip(),

    "Product Manager": """
We are hiring a Product Manager.

Required Skills: Product roadmap planning, stakeholder communication, data-driven decision making, 3+ years of experience.
Preferred Skills: SQL, Agile/Scrum certification, experience with B2B or B2C SaaS products.
Education: Bachelor's degree in a relevant field or equivalent experience.

Responsibilities:
- Define and prioritize product roadmap based on user needs and business goals.
- Work closely with engineering, design, and marketing teams.
- Analyze product metrics and user feedback to guide decisions.
- Write clear product requirement documents (PRDs).
""".strip(),

    "Marketing Specialist": """
We are hiring a Marketing Specialist.

Required Skills: Content creation, social media management, basic analytics (Google Analytics), 1+ years of experience.
Preferred Skills: SEO, email marketing platforms (Mailchimp, HubSpot), paid ads experience.
Education: Bachelor's degree in Marketing, Communications, or related field.

Responsibilities:
- Plan and execute marketing campaigns across channels.
- Create engaging content for social media and blog.
- Track and report on campaign performance.
- Collaborate with design and sales teams.
""".strip(),

    "Customer Support Representative": """
We are hiring a Customer Support Representative.

Required Skills: Excellent written and verbal communication, problem-solving, patience, 1+ years of customer-facing experience.
Preferred Skills: Experience with helpdesk software (Zendesk, Intercom), basic technical troubleshooting.
Education: High school diploma or equivalent; Bachelor's degree a plus.

Responsibilities:
- Respond to customer inquiries via email, chat, and phone.
- Troubleshoot and resolve product issues.
- Document common issues and contribute to knowledge base.
- Escalate complex issues to the appropriate team.
""".strip(),
}


def get_template_names() -> list:
    """Returns the list of available template names, for a UI dropdown."""
    return list(ROLE_TEMPLATES.keys())


def get_template(name: str) -> str:
    """
    Returns the template text for a given role name.

    Beginner note: returns an empty string (not an error) if the name
    isn't found, so a UI dropdown can safely call this without needing
    a try/except every time.
    """
    return ROLE_TEMPLATES.get(name, "")