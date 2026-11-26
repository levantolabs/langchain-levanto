declare const __PACKAGE_VERSION__: string;

export const VERSION: string = typeof __PACKAGE_VERSION__ === 'string' ? __PACKAGE_VERSION__ : '0.0.0';
export const USER_AGENT = `langchain-levanto-js/${VERSION}`;
export const DEFAULT_BASE_URL = 'https://api.levanto.ai';
