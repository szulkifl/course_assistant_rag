import { useState } from 'react';

const API_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000/api';

function App() {
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState(null);
  const [error, setError] = useState('');
  const [isLoading, setIsLoading] = useState(false);

  async function handleSubmit(event) {
    event.preventDefault();

    const trimmedQuestion = question.trim();
    if (!trimmedQuestion) {
      return;
    }

    setIsLoading(true);
    setError('');
    setAnswer(null);

    try {
      const response = await fetch(`${API_URL}/rag/ask`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ question: trimmedQuestion }),
      });

      if (!response.ok) {
        throw new Error('The assistant API returned an error.');
      }

      setAnswer(await response.json());
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setIsLoading(false);
    }
  }

  return (
    <main className="app-shell">
      <section className="assistant-panel" aria-labelledby="assistant-title">
        <div className="panel-heading">
          <p className="eyebrow">Course Assistant</p>
          <h1 id="assistant-title">Ask a course question</h1>
        </div>

        <form className="question-form" onSubmit={handleSubmit}>
          <label htmlFor="question">Question</label>
          <textarea
            id="question"
            name="question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="What should I review before the next lecture?"
            rows={5}
          />
          <button type="submit" disabled={isLoading || !question.trim()}>
            {isLoading ? 'Asking...' : 'Ask assistant'}
          </button>
        </form>

        {error ? <p className="status error">{error}</p> : null}

        {answer ? (
          <section className="answer-block" aria-label="Assistant answer">
            <h2>Answer</h2>
            <p>{answer.answer}</p>

            {answer.sources?.length ? (
              <div className="sources">
                <h3>Sources</h3>
                <ul>
                  {answer.sources.map((source) => (
                    <li key={`${source.title}-${source.location ?? 'source'}`}>
                      <span>{source.title}</span>
                      {source.location ? <small>{source.location}</small> : null}
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </section>
        ) : null}
      </section>
    </main>
  );
}

export default App;
