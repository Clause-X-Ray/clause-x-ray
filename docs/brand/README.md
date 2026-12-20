# Logo files

- `avatar.png`: 1024 x 1024 avatar for the GitHub and Hugging Face organizations. Fixed light
  background, so it reads on light and dark themes; margin for rounded avatar corners.
- `avatar.svg`: its source. Same geometry as the app logo (`frontend/public/favicon.svg`,
  `LogoMark` in `frontend/src/icons.tsx`), with fixed light-mode colours.

To render the PNG again, any SVG renderer works, for example with sharp in Node:
`sharp("avatar.svg", { density: 300 }).resize(1024, 1024).png().toFile("avatar.png")`.
