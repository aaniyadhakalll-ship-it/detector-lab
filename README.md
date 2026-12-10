# golden hour ✦

A rare-answer trivia game, my own take on Krillion. Each round has 7 prompts like "Name a dog breed". Lots of answers are right, but the obvious ones barely score. The rarer the answer, the more points you get.

| Tier | Points |
|---|---|
| Basic | 10 |
| Not Bad | 30 |
| Rare | 60 |
| Ultra Rare | 85 |
| Legendary | 100 |

- **Unlimited rounds.** Play as many as you want.
- **No repeats.** A prompt won't come back until you've played every prompt in the bank. Then the bank reshuffles. Progress is saved in your browser.
- **Retries.** If an answer isn't on the list, keep guessing until the 25-second timer runs out. You can also turn on no-timer mode.
- **Forgiving matching.** Capitals, accents, "the", plurals and small typos are ignored.

## Files
- `index.html`: the game (styles and logic)
- `questions.js`: the question bank (103 prompts)
- `city.jpg`: the background photo (swap in any photo with the same name)

## Run it on GitHub Pages
1. Push these files to a repo.
2. Go to **Settings → Pages**, choose your main branch and `/ (root)`, then save.
3. Your game will be live at `https://<your-username>.github.io/<repo-name>/`.

## Add your own prompts
Add a line to `questions.js`:
```js
["music","Name a girl group", "spice girls;destiny's child", "tlc;little mix", "en vogue;the supremes", "salt-n-pepa|salt n pepa;xscape", "the shaggs;the ronettes"],
```
The format is: category, prompt, then 5 tiers from most obvious to rarest. Separate answers with `;`. Separate alternative spellings of the same answer with `|`.
