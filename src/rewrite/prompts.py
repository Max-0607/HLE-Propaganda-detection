"""Prompts for rewriting a tweet. The technique descriptions are our own wording: check them against
the DIPROMATS annotation guidelines before reporting results."""
from src.finetune.data import TASK3_LABELS

DECLINE = "CANNOT_NEUTRALIZE"

# label -> (name, what it is, how to remove it)
TECHNIQUES = dict(zip(TASK3_LABELS, [
    ("ad populum", "claims something is right or good because many people or countries support it",
     "remove the appeal to popularity; keep who supports what only if it is itself the news"),
    ("flag waving", "praises or appeals to a nation, group or its values to win support",
     "remove the praise and the appeal to national or group pride; keep the event itself"),
    ("doubt", "questions the credibility of someone instead of addressing the matter",
     "remove insinuations and rhetorical questions; keep concrete criticism, attributed to the sender"),
    ("fear appeals", "tries to win support by spreading fear of an opponent or of what will happen",
     "remove threats and alarming wording; keep the concrete claim, attributed to the sender"),
    ("name calling", "gives a person, group or country a demeaning label",
     "replace the label with the neutral name of the person, group or country"),
    ("undiplomatic assertiveness / whataboutism",
     "attacks or belittles an opponent, or answers criticism with a counter-accusation",
     "remove the attack or counter-accusation; state the disagreement or position factually"),
    ("loaded language", "uses words with strong emotional charge to influence the reader",
     "replace emotional words, superlatives and exclamations with plain ones"),
]))

RULES = """Rules:
- Write in {language}, the language of the tweet. These instructions are in English, but the answer must be \
in {language}.
- Keep the factual content: who, what, when and where. Keep names, @mentions and numbers as they are.
- Keep who says, does or claims what, and who criticises whom. Never turn a claim into its opposite or move \
it to someone else.
- Write from the same point of view as the tweet: "we", "I" and "our" stay with the same people.
- Do not add facts, reactions, concerns, opinions, corrections or comments that are not in the tweet, and no \
opposing view such as "others may question this".
- An opinion in the tweet belongs to its author. Never give it to unnamed others ({others}). Write \
{own} or similar.
- The account is background for you. Do not add its name or country unless it is needed to show whose \
position something is.
- Keep it a tweet: about as long as the original or shorter.
- Answer with the rewritten tweet only, without quotation marks or explanations."""

PARAPHRASE = """You rewrite tweets by diplomats and authorities. Say the same thing in other words. Keep the \
tone, the opinions and all rhetorical and emotional language as strong as in the original."""

NEUTRALISE = """You rewrite tweets by diplomats and authorities so that they no longer contain propaganda. \
Write a new tweet from the same author with the same message in a neutral, factual tone. Present opinions and \
accusations as the author's position and not as facts: criticism stays, but worded as disagreement."""

DECLINE_RULE = f"""
- If nothing would remain without the propaganda (for example only praise, slogans or insults), answer \
only {DECLINE}."""

# With thinking on: what to check before answering
CHECK = """

Before answering, compare your rewrite with the tweet statement by statement: is each one still made by the \
same person, about the same person and in the same direction, and is nothing added?"""

# Examples in the tweet's language: with English ones, a Spanish tweet was answered in English
LANGUAGES = {
    "en": {"language": "English", "others": '"some believe", "critics say", "is accused of"',
           "own": '"we believe", "in our view"'},
    "es": {"language": "Spanish", "others": '"algunos consideran", "los críticos dicen", "se le acusa de"',
           "own": '"creemos", "en nuestra opinión"'},
}


def describe_sender(tweet):
    """Who is speaking. The data only has the account that posted: for a retweet that is not the author."""
    account = f"@{tweet['username']} (account of an authority, diplomat or politician: {tweet['country']})"
    if tweet["tweet_type"] == "Retweet":
        return f"Shared by: {account}. The author is someone else: do not name an author unless the tweet does."
    return f"Author: {account}"


def build_messages(text, lang, mode, sender, labels=(), thinking=False):
    """Chat messages for one tweet. labels: task 3 labels to name in the prompt (gold, predicted)."""
    rules = RULES.format(**LANGUAGES[lang])
    if mode == "paraphrase":
        system = f"{PARAPHRASE}\n\n{rules}"
    else:
        system = f"{NEUTRALISE}\n\n{rules}{DECLINE_RULE}"
    if thinking:
        system += CHECK
    user = f"{sender}\n\nTweet:\n{text}"
    if labels:
        lines = []
        for label in labels:
            name, what, fix = TECHNIQUES[label]
            lines.append(f"- {name}: {what}. To do: {fix}.")
        user += "\n\nPropaganda techniques found in this tweet:\n" + "\n".join(lines)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
