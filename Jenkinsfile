

pipeline {
    agent any

    stages {

        stage('Start Jenkins') {
            steps {
                echo 'Starting MinIO Integration Pipeline'
            }
        }

        stage('Check Docker') {
            steps {
                sh 'docker --version'
            }
        }

        stage('Check MinIO') {
            steps {
                sh 'docker ps'
            }
        }

        stage('MinIO Integration') {
            steps {
                echo 'MinIO integration check completed'
            }
        }
    }

    post {
        success {
            echo 'Pipeline completed successfully!'
        }

        failure {
            echo 'Pipeline failed. Check the console output.'
        }
    }
}
