# OULAD Entity-Relationship Diagram

Deliverable of Phase 1 (Data Understanding). The dataset consists of seven tables
linked as shown below. Primary/foreign keys follow the OULAD schema: a course is
identified by `(code_module, code_presentation)`; a student by `id_student`; an
assessment by `id_assessment`; a VLE resource by `id_site`.

```mermaid
erDiagram
    COURSES ||--o{ ASSESSMENTS : "offers (code_module, code_presentation)"
    COURSES ||--o{ VLE : "hosts (code_module, code_presentation)"
    COURSES ||--o{ STUDENT_REGISTRATION : "registers"
    COURSES ||--o{ STUDENT_INFO : "enrols"
    COURSES ||--o{ STUDENT_VLE : "activity in"

    STUDENT_INFO ||--o{ STUDENT_REGISTRATION : "has (id_student)"
    STUDENT_INFO ||--o{ STUDENT_VLE : "clicks (id_student)"
    STUDENT_INFO ||--o{ STUDENT_ASSESSMENT : "submits (id_student)"

    VLE ||--o{ STUDENT_VLE : "accessed via (id_site)"

    ASSESSMENTS ||--o{ STUDENT_ASSESSMENT : "taken as (id_assessment)"

    COURSES {
        string code_module PK
        string code_presentation PK
        int module_presentation_length
    }
    ASSESSMENTS {
        string code_module FK
        string code_presentation FK
        int id_assessment PK
        string assessment_type
        int date
        double weight
    }
    VLE {
        string code_module FK
        string code_presentation FK
        int id_site PK
        string activity_type
        int week_from
        int week_to
    }
    STUDENT_INFO {
        string code_module FK
        string code_presentation FK
        int id_student PK
        string gender
        string region
        string highest_education
        string imd_band
        string age_band
        int num_of_prev_attempts
        int studied_credits
        string disability
        string final_result
    }
    STUDENT_REGISTRATION {
        string code_module FK
        string code_presentation FK
        int id_student FK
        int date_registration
        int date_unregistration
    }
    STUDENT_ASSESSMENT {
        int id_assessment FK
        int id_student FK
        int date_submitted
        int is_banked
        int score
    }
    STUDENT_VLE {
        string code_module FK
        string code_presentation FK
        int id_student FK
        int id_site FK
        int date
        int sum_click
    }
```

## Relationships (cardinality)

| From | To | Cardinality | Meaning |
|---|---|---|---|
| courses | assessments | 1 : N | Each course offers several assessments (206 total). |
| courses | vle | 1 : N | Each course hosts several VLE resources (6,364 total). |
| courses | studentInfo | 1 : N | Each course enrols many students (32,593 total). |
| courses | studentRegistration | 1 : N | One registration record per enrolment. |
| courses | studentVle | 1 : N | Click records are scoped to a course. |
| studentInfo | studentRegistration | 1 : 1 | Registration details for the same student-course pair. |
| studentInfo | studentVle | 1 : N | A student generates many click records (10.66M total). |
| studentInfo | studentAssessment | 1 : N | A student submits several assessments (173,912 rows). |
| vle | studentVle | 1 : N | Each resource is clicked by many students. |
| assessments | studentAssessment | 1 : N | Each assessment has many submissions. |

Note: `studentInfo` and `studentRegistration` share the same composite key
(`code_module`, `code_presentation`, `id_student`); `studentAssessment` links by
`id_assessment` + `id_student`; `studentVle` is the interaction fact table.
