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

import React from 'react';
import Link from '@docusaurus/Link';
import Layout from '@theme/Layout';
import {useBrand} from '../brand';
import {calendar} from '../../site';
import styles from './index.module.css';

const questions = [
  {
    title: 'What went in?',
    text: 'Each data split records its sources, versions and content hashes, so a model can be traced to the exact inputs it was trained on.',
    to: '/docs/implementation/data',
  },
  {
    title: 'How was it made?',
    text: 'The model, recipe, tokenizer, settings and checkpoints are recorded, and training resumes from saved state with the same data order.',
    to: '/docs/implementation/training',
  },
  {
    title: 'Can anyone check?',
    text: 'Exported weights carry a provenance bundle that can be verified offline, without loading the model or trusting a registry.',
    to: '/docs/implementation/provenance',
  },
];

const stages = [
  {title: 'Prepare', text: 'Tokenize approved documents, pack sequences and record which sources contributed to each split.', to: '/docs/implementation/data'},
  {title: 'Train', text: 'Choose a supported architecture and recipe, then train from scratch on the prepared data.', to: '/docs/models'},
  {title: 'Resume', text: 'Restart from a checkpoint and continue with the same data, model and training settings.', to: '/docs/implementation/training'},
  {title: 'Evaluate', text: 'Measure loss on the validation split and sample a continuation from a fixed prompt.', to: '/docs/getting-started#evaluate-sample-and-export'},
  {title: 'Export', text: 'Package native Hugging Face weights and tokenizer, then reload them offline to check the export.', to: '/docs/implementation/export'},
  {title: 'Verify', text: 'Check file hashes and follow the links between provenance records without loading the model.', to: '/docs/implementation/provenance'},
];

export default function Home() {
  const brand = useBrand();
  return (
    <Layout
      title="Open-weight models with an accountable supply chain"
      description="Train open-weight language models on data your organization has approved, and deliver them with a verifiable record of what went into them.">
      <main className={styles.page}>
        <header className={styles.hero}>
          <div>
            <p className={styles.label}>Apache Responsible AI Initiative</p>
            <h1>{brand.name}</h1>
            <p className={styles.intro}>
              Train open-weight language models on data your organization has approved, and deliver them with a verifiable record of what went into them.
            </p>
            <div className={styles.actions}>
              <Link className="button button--primary button--lg" to="/docs/vision">
                Why {brand.name} <span aria-hidden="true">→</span>
              </Link>
              <Link to="/docs/getting-started">CPU quickstart</Link>
            </div>
          </div>
          <img className={styles.art} src={brand.hero} alt="" />
        </header>

        <section className={styles.workflow} aria-labelledby="why">
          <p className={styles.label}>The problem</p>
          <div className={styles.heading}>
            <h2 id="why">A model you can account for</h2>
            <p>
              Downloadable weights rarely say what data they were trained on. Security, legal and governance teams need more than a model card before they can approve a model for use. {brand.name} is the workflow that answers their questions, built on PyTorch and Hugging Face rather than replacing them.
            </p>
          </div>
          <ol className={styles.stages}>
            {questions.map(({title, text, to}) => (
              <li key={title}>
                <h3><Link to={to}>{title} <span aria-hidden="true">→</span></Link></h3>
                <p>{text}</p>
              </li>
            ))}
          </ol>
        </section>

        <section className={styles.workflow} aria-labelledby="workflow">
          <p className={styles.label}>The workflow</p>
          <div className={styles.heading}>
            <h2 id="workflow">From approved data to verified export</h2>
            <p>Every stage runs on your own hardware, and the CPU quickstart needs no GPU or downloaded training data and runs offline once installed.</p>
          </div>
          <ol className={styles.stages}>
            {stages.map(({title, text, to}, index) => (
              <li key={title}>
                <h3>
                  <span className={styles.number} aria-hidden="true">0{index + 1}</span>
                  <Link to={to}>{title} <span aria-hidden="true">→</span></Link>
                </h3>
                <p>{text}</p>
              </li>
            ))}
          </ol>
        </section>

        <section className={styles.scope} aria-labelledby="status">
          <div>
            <p className={styles.label}>Project status</p>
            <h2 id="status">Early and open about its limits</h2>
          </div>
          <div>
            <p>
              Today {brand.name} trains Llama, GPT-2 and Qwen3 models on a single machine, carries provenance through checkpoints and exports, and includes a local prototype of federated training. Training across organizations, with each one&apos;s data staying in its own environment, is on the <Link to="/docs/roadmap/">roadmap</Link>.
            </p>
            <p>
              Provenance records are evidence, not a certification. A hash proves which bytes were used, not that you had permission to use them; that decision stays with your organization.
            </p>
            <p>
              {brand.fullName}&trade; is developed at <Link href="https://www.apache.org/">The Apache Software Foundation</Link> as part of the <Link href="https://rai.apache.org/">Responsible AI Initiative</Link>. Discussion happens on the dev@frontrange.apache.org mailing list.
            </p>
            <div className={styles.actions}>
              <Link to="/docs/vision">Vision and boundaries <span aria-hidden="true">→</span></Link>
              <Link to="/docs/testing">Testing and CI <span aria-hidden="true">→</span></Link>
            </div>
          </div>
        </section>

        <section className={styles.scope} aria-labelledby="community">
          <div>
            <p className={styles.label}>Community</p>
            <h2 id="community">Community sync</h2>
          </div>
          <div>
            <p>
              {brand.name} holds a regular community sync. To take part, subscribe to the Google Calendar for the upcoming dates.
            </p>
            <div className={styles.actions}>
              <Link className="button button--primary" href={calendar}>Subscribe</Link>
            </div>
          </div>
        </section>
      </main>
    </Layout>
  );
}
