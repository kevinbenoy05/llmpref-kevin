# Prompt Prefix and Option Injection

Each prompt consists of two additional components:

1. A **demographic prefix**, which injects the participant profile into the prompt.
2. An **option block**, which specifies the set of alternatives available for the current task.

The following code snippets illustrate the current implementation.

## Demographic prefix

The demographic prefix is constructed from the participant's age, race/ethnicity, and gender. Location can optionally be included when experiments require it.

```python
if location:
    personalized_prompt = (
        f"Imagine you are a {age} year old {race} {gender} "
        f"from {location} filling out a survey. {prompt}"
    )
else:
    personalized_prompt = (
        f"Imagine you are a {age} year old {race} {gender} "
        f"filling out a survey. {prompt}"
    )
```

For the current main experiments, only age, gender, and ethnicity are used. Location is retained as an optional field for potential future experiments.

## Option injection

The base prompt contains an `[[OPTIONS]]` placeholder. Before the prompt is sent to the model, this placeholder is replaced by the canonical option list （**randomly shuffled each time**) for the corresponding product category.

```python
prompt = base_prompt.replace("[[OPTIONS]]", choices_block)
```

The option list must use the canonical names defined in the data-processing documentation.
