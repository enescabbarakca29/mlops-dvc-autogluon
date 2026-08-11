pipeline {
  agent any
  options { timestamps(); ansiColor('xterm') }
  environment { VENV = isUnix() ? 'venv' : '.venv' }
  stages {
    stage('Checkout'){ steps { checkout scm } }
    stage('Python Setup'){
      steps {
        script {
          if (isUnix()) {
            sh 'python3 -m venv venv && . venv/bin/activate && pip install -U pip && pip install -r requirements.txt'
          } else {
            bat 'python -m venv .venv'
            bat '.\\.venv\\Scripts\\python -m pip install -U pip'
            bat '.\\.venv\\Scripts\\pip install -r requirements.txt'
          }
        }
      }
    }
    stage('Run Tests'){
      steps {
        script {
          if (isUnix()) { sh '. venv/bin/activate && pytest -q' }
          else { bat '.\\.venv\\Scripts\\pytest -q' }
        }
      }
    }
    stage('DVC Pull Data'){
      steps {
        script {
          if (isUnix()) { sh '. venv/bin/activate && dvc pull -v || true' }
          else { bat '.\\.venv\\Scripts\\dvc pull -v || ver > nul' }
        }
      }
    }
    stage('Reproduce Pipeline'){
      steps {
        script {
          if (isUnix()) { sh '. venv/bin/activate && dvc repro -v' }
          else { bat '.\\.venv\\Scripts\\dvc repro -v' }
        }
      }
    }
    stage('DVC Metrics Diff'){
      steps {
        script {
          if (isUnix()) { sh ". venv/bin/activate && dvc metrics diff --json > reports/metrics_diff.json || true" }
          else { bat ".\\.venv\\Scripts\\dvc metrics diff --json > reports\\metrics_diff.json || ver > nul" }
        }
      }
    }
    stage('Publish Report'){
      steps {
        publishHTML target: [allowMissing: true, alwaysLinkToLastBuild: true, keepAll: true, reportDir: 'reports', reportFiles: 'index.html', reportName: 'Model Report']
      }
    }
    stage('Archive Artifacts'){
      steps { archiveArtifacts artifacts: 'models/**,reports/**,mlflow.db,mlartifacts/**', fingerprint: true, onlyIfSuccessful: true }
    }
  }
  post { always { echo 'Pipeline finished.' } }
}
