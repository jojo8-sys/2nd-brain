# Spaced Repetition

How to remember what you study, with a small script to plan reviews. #learning #memory

## Why spacing works

Each successful recall slows down forgetting. Reviewing just before you would forget gives the largest
gain for the least effort. Re-reading feels productive but mostly builds familiarity, not recall.

## A simple schedule

| Review | Days after learning |
| ------ | ------------------- |
| First  | 1                   |
| Second | 3                   |
| Third  | 7                   |
| Fourth | 21                  |

## Planning script

```python
# This line is a comment, not a heading
## Neither is this one
def next_review(day, factor=2.5):
    return round(day * factor)
```

Setext heading
--------------

Older notes use this style for headings, and it should still be found.

## Common mistakes

- Making cards that test two ideas at once.
- Marking a card as known after recognising the answer instead of producing it.
