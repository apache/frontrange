/*
 *  Licensed to the Apache Software Foundation (ASF) under one
 *  or more contributor license agreements.  See the NOTICE file
 *  distributed with this work for additional information
 *  regarding copyright ownership.  The ASF licenses this file
 *  to you under the Apache License, Version 2.0 (the
 *  "License"); you may not use this file except in compliance
 *  with the License.  You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 *  Unless required by applicable law or agreed to in writing,
 *  software distributed under the License is distributed on an
 *  "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 *  KIND, either express or implied.  See the License for the
 *  specific language governing permissions and limitations
 *  under the License.
*/

export const deployment = {
  url: 'https://frontrange.apache.org',
  baseUrl: '/',
  repository: 'https://github.com/apache/frontrange',
};

export const brand = {
  name: 'Front Range',
  // Full name for first mentions and the trademark notice.
  fullName: 'Apache Front Range',
  primary: '#315d91',
  dark: '#90c6ff',
  logo: `${deployment.baseUrl}img/frontrange/logo.svg`,
  hero: `${deployment.baseUrl}img/frontrange/hero.svg`,
};

export const lists = {
  dev: 'dev@frontrange.apache.org',
  devArchive: 'https://lists.apache.org/list.html?dev@frontrange.apache.org',
};

// Public Google Calendar with the community sync. The link offers to add the
// calendar to the visitor's own; `u/0` is their default Google account.
export const calendar =
  'https://calendar.google.com/calendar/u/0?cid=MmQ4OTgyYjczMDUyMWJjMjNmYWNhMTA3N2RiNGJiY2E0N2VhZTYxZmFiZmM4NTAyNDg3NTZlNzk2NDM1OTNhZEBncm91cC5jYWxlbmRhci5nb29nbGUuY29t';

// Links every ASF project site must carry (checked by whimsy.apache.org/site).
export const asfLinks = [
  {label: 'The Apache Software Foundation', href: 'https://www.apache.org/'},
  {label: 'License', href: 'https://www.apache.org/licenses/'},
  {label: 'Events', href: 'https://www.apache.org/events/current-event.html'},
  {label: 'Security', href: 'https://www.apache.org/security/'},
  {label: 'Sponsorship', href: 'https://www.apache.org/foundation/sponsorship.html'},
  {label: 'Thanks', href: 'https://www.apache.org/foundation/thanks.html'},
  {label: 'Privacy', href: 'https://privacy.apache.org/policies/privacy-policy-public.html'},
];

export const legalNotice =
  `Copyright © ${new Date().getFullYear()} The Apache Software Foundation, ` +
  'licensed under the Apache License, Version 2.0. ' +
  `${brand.fullName}, Apache, and the Apache logo are trademarks of ` +
  'The Apache Software Foundation. All other marks mentioned may be trademarks ' +
  'or registered trademarks of their respective owners.';

export const organization = {
  // Optional status banner, e.g. for release announcements.
  announcement: '',
};
