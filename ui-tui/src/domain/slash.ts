export const looksLikeSlashCommand = (text: string) =>
  /^\/(?:(?:project|user|universal|builtin|external_mcp|skillpack|local)\/)?[^\s/]+(?:\s|$)/.test(text) ||
  /^\/(?:\s|$)/.test(text)

export const parseSlashCommand = (cmd: string) => {
  const [name = '', ...rest] = cmd.slice(1).split(/\s+/)

  return { arg: rest.join(' '), cmd, name: name.toLowerCase() }
}
